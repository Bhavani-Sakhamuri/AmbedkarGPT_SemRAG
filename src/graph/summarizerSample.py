import json
import logging
from pathlib import Path
from typing import Dict, List
from src.llm.llm_client import LLMClient

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class CommunitySummarizer:
    """
    Summarizes communities using LLM.
    Supports top-N communities and batch processing.
    """

    def __init__(self, output_path: str, top_n: int = 50, batch_size: int = 1, summary_sentences: int = 3):
        self.llm = LLMClient()
        self.output_path = output_path
        self.top_n = top_n
        self.batch_size = batch_size
        self.summary_sentences = summary_sentences

    def summarize(self, communities: Dict[int, List[str]], chunks: List[Dict]) -> Dict[int, str]:
        """
        Summarize each community and return a dictionary:
        {community_id: summary_text}
        """
        summaries = {}

        # Sort communities by size (largest first)
        sorted_communities = dict(
            sorted(communities.items(), key=lambda x: len(x[1]), reverse=True)
        )

        # Keep only top-N communities
        selected_communities = dict(list(sorted_communities.items())[:self.top_n])
        logger.info(f"Summarizing top {len(selected_communities)} communities out of {len(communities)} total")

        for cid, nodes in selected_communities.items():
            # Collect chunk texts for this community
            node_texts = []
            for chunk in chunks:
                if "community_id" in chunk and chunk["community_id"] == cid:
                    node_texts.append(chunk["text"])

            # Flatten text for prompt
            community_text = "\n".join(node_texts)
            prompt = (
                f"Summarize the following KG community in {self.summary_sentences} sentences:\n"
                f"{community_text}"
            )

            summary = self.llm.generate(prompt)
            summaries[cid] = summary

        # Save all summaries
        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(summaries)} community summaries → {self.output_path}")
        return summaries
