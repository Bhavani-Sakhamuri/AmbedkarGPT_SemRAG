# src/llm/llm_client.py

import os
import logging
from langchain_community.chat_models import ChatOllama

# from langchain.chat_models import Ollama
from langchain_core.messages import HumanMessage
#from langchain.schema import HumanMessage

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class LLMClient:
    """
    Wrapper around Ollama LLM (Mistral-7B) using LangChain.
    """

    def __init__(self, model_name: str = "llama3.2:1b"):
        self.model_name = model_name
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.client = ChatOllama(model=model_name, base_url=base_url)

    def generate(self, prompt: str) -> str:
        try:
            response = self.client.invoke([HumanMessage(content=prompt)])
            #response = self.client([HumanMessage(content=prompt)])
            text = response.content
            logger.info("LLM response generated successfully")
            return text
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return ""
