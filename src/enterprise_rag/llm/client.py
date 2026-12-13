"""OpenAI-compatible LLM provider client."""

from typing import Any

from openai import OpenAI


class OpenAICompatibleLLM:
    """Generate responses through an OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 300.0,
        reasoning_effort: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body

        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a response using provider-specific options."""

        request_options: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 512,
        }

        if self.reasoning_effort is not None:
            request_options["reasoning_effort"] = self.reasoning_effort

        if self.extra_body is not None:
            request_options["extra_body"] = self.extra_body

        response = self._client.chat.completions.create(
            **request_options,
        )

        if not response.choices:
            raise RuntimeError("LLM returned no response choices.")

        content = response.choices[0].message.content

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM returned an empty response.")

        return content.strip()

    def close(self) -> None:
        """Close the underlying HTTP client."""

        self._client.close()
