"""LLM factory: Groq (hosted, default) or Ollama (fully local)."""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import Settings


class LLMConfigError(RuntimeError):
    pass


def make_llm(settings: Settings, model: str | None = None, temperature: float | None = None) -> BaseChatModel:
    model = model or settings.llm_model
    temperature = settings.temperature if temperature is None else temperature

    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            raise LLMConfigError("GROQ_API_KEY is not set. Add it to .env or the environment.")
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature, api_key=settings.groq_api_key, timeout=60, max_retries=2)

    if settings.llm_provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as e:
            raise LLMConfigError("pip install langchain-ollama to use LLM_PROVIDER=ollama") from e
        return ChatOllama(model=model, temperature=temperature, base_url=settings.ollama_base_url)

    raise LLMConfigError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")
