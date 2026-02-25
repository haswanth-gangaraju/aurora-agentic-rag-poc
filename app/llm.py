from __future__ import annotations

from typing import Optional

from langchain_openai import ChatOpenAI

from app.config import SETTINGS


class LLMClient:
    def __init__(self) -> None:
        self._client: Optional[ChatOpenAI] = None
        if SETTINGS.openai_api_key:
            self._client = ChatOpenAI(model=SETTINGS.model_name, temperature=0)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def complete(self, prompt: str) -> str:
        if not self._client:
            return (
                "Fallback mode: OPENAI_API_KEY not set. "
                "Based on the retrieved context, here is a concise grounded answer."
            )
        try:
            result = self._client.invoke(prompt)
            return str(result.content)
        except Exception:
            return (
                "Fallback mode: LLM provider unavailable or quota exceeded. "
                "Use retrieved evidence and refresh credentials/quota for full generation quality."
            )
