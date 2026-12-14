"""Configuration helpers for loading LLM settings and creating chat models."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = REPO_ROOT / ".env"
DEFAULT_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"
DEFAULT_MODEL = "Qwen-27B"
_PLACEHOLDER_API_KEY = "your_api_key_here"


@dataclass(frozen=True)
class LLMSettings:
    """Resolved OpenAI-compatible LLM endpoint settings."""

    base_url: str
    api_key: str
    model: str


def load_llm_settings(*, require_api_key: bool = True) -> LLMSettings:
    """Load LLM connection settings from `.env` and environment variables."""
    load_dotenv(DEFAULT_ENV_PATH)

    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if require_api_key and (not api_key or api_key == _PLACEHOLDER_API_KEY):
        raise ValueError(
            "OPENAI_API_KEY is missing or still set to the placeholder value. "
            "Configure a valid key in your .env file."
        )

    return LLMSettings(base_url=base_url, api_key=api_key, model=model)


def create_chat_model(
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 60.0,
) -> ChatOpenAI:
    """Instantiate a configured `ChatOpenAI` client for Lumiere helpdesk."""
    settings = load_llm_settings(require_api_key=True)
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
