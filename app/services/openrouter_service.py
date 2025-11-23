from __future__ import annotations

from typing import Optional

import httpx
from loguru import logger

from ..config import settings


class OpenRouterService:
    API_URL = "https://openrouter.ai/api/v1/chat/completions"
    MODEL_GROK = "x-ai/grok-3-mini"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.openrouter_api_key
        if not self._api_key:
            raise RuntimeError("OpenRouter API key (OPENROUTER_API_KEY) не задан.")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=60, headers=headers)

    async def close(self) -> None:
        await self._client.aclose()

    async def generate_grok_prompt(self, topic: str) -> str:
        system_prompt = (
            "Ты генерируешь краткие, выразительные промпты для модели Grok Imagine. "
            "Используй прямые формулировки без цензуры, но избегай перечислений правил. "
            "Отвечай только готовым промптом, без комментариев и пояснений."
        )
        payload = {
            "model": self.MODEL_GROK,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": topic},
            ],
        }

        response = await self._client.post(self.API_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:  # noqa: PERF203
            logger.error("OpenRouter ответ без ожидаемых полей: {}", data)
            raise RuntimeError("OpenRouter не вернул текст промпта") from exc


