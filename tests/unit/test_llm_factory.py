"""Tests for LLM provider construction."""

import pytest
from pydantic import SecretStr

from enterprise_rag.core.config import Settings
from enterprise_rag.llm import factory


@pytest.fixture
def mock_llm_constructor(monkeypatch):
    """Replace the real client with a constructor that captures arguments."""

    captured = {}

    def fake_constructor(**kwargs):
        captured.update(kwargs)
        return captured

    monkeypatch.setattr(
        factory,
        "OpenAICompatibleLLM",
        fake_constructor,
    )

    return captured


def test_create_ollama_provider(mock_llm_constructor):
    settings = Settings(
        _env_file=None,
        llm_provider="ollama",
        llm_base_url="http://localhost:11434/v1",
        llm_api_key="ollama",
        llm_model="qwen3.5:4b",
        llm_timeout_seconds=120,
    )

    provider = factory.create_llm_provider(settings)

    assert provider is mock_llm_constructor
    assert provider == {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "model": "qwen3.5:4b",
        "timeout": 120,
        "extra_body": {"reasoning_effort": "none"},
    }


def test_create_gemini_provider(mock_llm_constructor):
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=SecretStr("test-gemini-key"),
        gemini_base_url="https://example.com/gemini/",
        gemini_model="test-gemini-model",
        gemini_reasoning_effort="minimal",
        llm_timeout_seconds=90,
    )

    provider = factory.create_llm_provider(settings)

    assert provider is mock_llm_constructor
    assert provider == {
        "base_url": "https://example.com/gemini/",
        "api_key": "test-gemini-key",
        "model": "test-gemini-model",
        "timeout": 90,
        "reasoning_effort": "minimal",
    }


def test_gemini_requires_api_key():
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=SecretStr(""),
    )

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        factory.create_llm_provider(settings)


def test_create_openai_provider(mock_llm_constructor):
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key=SecretStr("test-openai-key"),
        openai_base_url="https://api.openai.com/v1",
        openai_model="test-openai-model",
        llm_timeout_seconds=60,
    )

    provider = factory.create_llm_provider(settings)

    assert provider is mock_llm_constructor
    assert provider == {
        "base_url": "https://api.openai.com/v1",
        "api_key": "test-openai-key",
        "model": "test-openai-model",
        "timeout": 60,
        "reasoning_effort": "none",
    }


def test_openai_requires_api_key():
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key=SecretStr(""),
    )

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        factory.create_llm_provider(settings)
