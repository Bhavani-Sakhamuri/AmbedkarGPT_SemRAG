# src/llm/prompt_templates.py

"""
All prompt templates for SemRAG LLM answer generation.
Focus on citation-aware answers.
"""

from typing import List, Dict

class PromptTemplates:

    @staticmethod
    def citation_prompt(query: str, chunks: List[Dict]) -> str:
        """
        Builds a prompt including all retrieved chunks with provenance for citation.
        """
        context_str = ""
        for c in chunks:
            context_str += f"[Page {c['provenance'][0]['page']}] {c['text']}\n"

        prompt = f"""
You are a helpful AI assistant. Answer the following question using ONLY the context below.
Cite the source page(s) for each piece of information in your answer.

Question: {query}

Context:
{context_str}

Answer with citations inline in brackets, e.g., [Page 5].
"""
        return prompt
