"""Common interface for LLM providers."""

from typing import Protocol


class LLMProvider(Protocol):
    """Contract implemented by every LLM provider."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a response from system and user prompts."""
        ...

    def close(self) -> None:
        """Release provider resources."""
        ...
