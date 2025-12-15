import json
import logging
from pathlib import Path
from typing import Dict, List
from src.llm.llm_client import LLMClient

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class CommunitySummarizer:
    """
    Multi-level summarizer:

        Level 0 → Chunk summaries
        Level 1 → Entity-level summaries
        Level 2 → Community summaries
        Level 3 → Global community summary (optional)

    This increases quality because:
        - Llama 1B handles smaller texts well
        - Reduces refusals
        - Produces more accurate themes per community
    """

    def __init__(self, output_path: str):
        self.llm = LLMClient()
        self.output_path = output_path

    # ---------------------------------------------------------
    # LEVEL 0 — Chunk Summaries
    # ---------------------------------------------------------
    def summarize_chunk(self, text: str) -> str:
        prompt = f"""
You are a neutral academic summarizer.

You will receive a historical/documentary text excerpt.

Your task:
- Write a short **factual micro-summary** (1–2 sentences).
- No opinions, no moral judgments.
- If content includes religion/caste/politics, simply state:
  "The text discusses themes related to <topic>."

Text:
\"\"\"
{text}
\"\"\"

Write a short summary now:
"""
        return self.llm.generate(prompt)

    # ---------------------------------------------------------
    # LEVEL 1 — Entity-level Summaries
    # ---------------------------------------------------------
    def summarize_entity(self, entity: str, chunk_summaries: List[str]) -> str:
        joined = "\n".join(chunk_summaries[:10])

        prompt = f"""
You are a neutral academic summarizer.

You will receive:
1. An entity name from a Knowledge Graph.
2. A set of micro-summaries generated from the chunks where this entity appears.

Your job:
- Combine these micro-summaries into a **concise, factual entity-level summary**.
- 2–3 sentences max.
- Do NOT create interpretations, only summarize what the texts mention.
- If the content relates to sensitive domains, say:
  "This entity appears in discussions related to <topic>."

Entity:
{entity}

Micro-summaries:
\"\"\"
{joined}
\"\"\"

Now provide the entity-level summary:
"""
        return self.llm.generate(prompt)

    # ---------------------------------------------------------
    # LEVEL 2 — Community Summaries
    # ---------------------------------------------------------
    def summarize_community(self, community_id: int, nodes: List[str], entity_summaries: Dict[str, str]) -> str:
        partial = [f"{ent}: {entity_summaries[ent]}" for ent in nodes if ent in entity_summaries]
        combined = "\n".join(partial[:20])

        prompt = f"""
You are a neutral academic summarizer.

You will receive:
1. A list of entity-level summaries from a Knowledge Graph community.
2. These summaries reflect themes found in original historical texts.

Your task:
- Produce a **community-level summary** in 3–4 sentences.
- No opinions, no reinterpretation.
- If content relates to caste, religion, or politics, simply state:
  "This community discusses themes related to <topic> based on the source text."

Entities: {nodes}

Entity-level summaries:
\"\"\"
{combined}
\"\"\"

Write the community summary now:
"""
        return self.llm.generate(prompt)

    # ---------------------------------------------------------
    # Full hierarchical summarization pipeline
    # ---------------------------------------------------------
    def summarize(self, communities: Dict[int, List[str]], chunks: List[Dict]) -> Dict[int, str]:
        logger.info("Starting hierarchical summarization...")

        # -----------------------------------------------------
        # Step 1 — Summaries for each chunk
        # -----------------------------------------------------
        logger.info("Level 0: Summarizing chunks...")
        chunk_summaries = {}
        for chunk in chunks:
            cid = chunk["chunk_id"]
            chunk_summaries[cid] = self.summarize_chunk(chunk["text"])

        # Map entity -> list of chunk summaries
        entity_to_chunk_summaries = {}

        for chunk in chunks:
            text = chunk["text"]
            cid = chunk["chunk_id"]
            for entity_list in communities.values():
                for entity in entity_list:
                    if entity.lower() in text.lower():
                        entity_to_chunk_summaries.setdefault(entity, []).append(chunk_summaries[cid])

        # -----------------------------------------------------
        # Step 2 — Entity-level summaries
        # -----------------------------------------------------
        logger.info("Level 1: Summarizing entities...")
        entity_summaries = {}

        for entity, micro_sums in entity_to_chunk_summaries.items():
            entity_summaries[entity] = self.summarize_entity(entity, micro_sums)

        # -----------------------------------------------------
        # Step 3 — Community-level summaries
        # -----------------------------------------------------
        logger.info("Level 2: Summarizing communities...")
        community_summaries = {}

        for cid, nodes in communities.items():
            community_summaries[cid] = self.summarize_community(cid, nodes, entity_summaries)

        # Save
        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(community_summaries, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(community_summaries)} hierarchical summaries → {self.output_path}")

        return community_summaries
