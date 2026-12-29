"""Optional LLM client wrapper supporting Gemini, OpenAI, and deterministic fallback."""

from __future__ import annotations

import logging
from typing import Optional

from modules.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    get_active_llm_provider,
)

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin abstraction over optional cloud LLM providers.

    When no API key is configured, `is_available` is False and callers cleanly
    fall back to deterministic, evidence-grounded synthesis without failing.
    """

    def __init__(self) -> None:
        self.provider: str = get_active_llm_provider()

    @property
    def is_available(self) -> bool:
        return self.provider in {"gemini", "openai"}

    @property
    def status_label(self) -> str:
        if self.provider == "gemini":
            return f"Gemini ({GEMINI_MODEL})"
        if self.provider == "openai":
            return f"OpenAI ({OPENAI_MODEL})"
        return "Local Evidence Mode (No API Key)"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 700,
    ) -> Optional[str]:
        """Generate text via the configured LLM provider, or return None on fallback/error."""
        if not self.is_available:
            return None

        try:
            if self.provider == "gemini":
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                    ),
                )
                return (response.text or "").strip() or None

            if self.provider == "openai":
                from openai import OpenAI

                client = OpenAI(api_key=OPENAI_API_KEY)
                response = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content
                return (content or "").strip() or None

        except Exception as exc:  # pragma: no cover - network/provider dependent
            logger.warning("LLM provider '%s' failed; using local fallback: %s", self.provider, exc)
            return None

        return None
