# src/llm/answer_generator.py

import logging
from typing import List, Dict
from src.llm.llm_client import LLMClient
from src.llm.prompt_templates import PromptTemplates

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class AnswerGenerator:
    """
    Generates citation-aware answers using retrieved chunks and LLM.
    """

    def __init__(self):
        self.llm = LLMClient()

    def generate_answer(self, query: str, retrieved_chunks: List[Dict]) -> str:
        if not retrieved_chunks:
            logger.warning("No chunks provided for answer generation")
            return "No relevant information found."

        prompt = PromptTemplates.citation_prompt(query, retrieved_chunks)
        answer = self.llm.generate(prompt)

        logger.info("Answer generation completed")
        return answer
