"""Factory for constructing configured LLM providers."""

from enterprise_rag.core.config import Settings
from enterprise_rag.llm.base import LLMProvider
from enterprise_rag.llm.client import OpenAICompatibleLLM


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Create the LLM provider selected through application settings."""

    if settings.llm_provider == "ollama":
        return OpenAICompatibleLLM(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=settings.llm_timeout_seconds,
            extra_body={"reasoning_effort": "none"},
        )

    if settings.llm_provider == "gemini":
        api_key = settings.gemini_api_key.get_secret_value().strip()

        if not api_key:
            raise ValueError("GEMINI_API_KEY must be configured when LLM_PROVIDER=gemini.")

        return OpenAICompatibleLLM(
            base_url=settings.gemini_base_url,
            api_key=api_key,
            model=settings.gemini_model,
            timeout=settings.llm_timeout_seconds,
            reasoning_effort=settings.gemini_reasoning_effort,
        )

    if settings.llm_provider == "openai":
        api_key = settings.openai_api_key.get_secret_value().strip()

        if not api_key:
            raise ValueError("OPENAI_API_KEY must be configured when LLM_PROVIDER=openai.")

        return OpenAICompatibleLLM(
            base_url=settings.openai_base_url,
            api_key=api_key,
            model=settings.openai_model,
            timeout=settings.llm_timeout_seconds,
            reasoning_effort="none",
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
