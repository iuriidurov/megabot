"""Сервис для работы с Yandex GPT API"""
from __future__ import annotations

import json
from typing import Optional

import httpx
from loguru import logger

from ..config import settings


class YandexGPTService:
    """Сервис для взаимодействия с Yandex GPT через API"""

    def __init__(self, api_key: Optional[str] = None, folder_id: Optional[str] = None) -> None:
        """
        Инициализация сервиса Yandex GPT.
        
        Args:
            api_key: API ключ Yandex Cloud (только секретная часть, без идентификатора)
            folder_id: Идентификатор папки в Yandex Cloud
        """
        raw_api_key = api_key or settings.yandex_api_key
        self._folder_id = folder_id or settings.yandex_folder_id
        
        if not raw_api_key:
            raise RuntimeError("Yandex API key (YANDEX_API_KEY) не задан.")
        if not self._folder_id:
            raise RuntimeError("Yandex Folder ID (YANDEX_FOLDER_ID) не задан.")
        
        # Извлекаем только секретную часть ключа (до двоеточия, если оно есть)
        # Согласно документации Yandex, нужно использовать только секретную часть
        if ":" in raw_api_key:
            self._api_key = raw_api_key.split(":")[0]
            logger.info("Обнаружен формат 'СЕКРЕТНЫЙ_КЛЮЧ:ИДЕНТИФИКАТОР'. Используется только секретная часть.")
        else:
            self._api_key = raw_api_key
        
        # Логируем первые и последние символы ключа для отладки (без полного раскрытия)
        key_preview = f"{self._api_key[:10]}...{self._api_key[-10:]}" if len(self._api_key) > 20 else "***"
        logger.info(f"YandexGPTService инициализирован. API ключ (превью): {key_preview}")
        
        self._model_uri = f"gpt://{self._folder_id}/yandexgpt/latest"
        self._headers = {
            "Authorization": f"Api-Key {self._api_key}",
            "Content-Type": "application/json"
        }
        self._base_url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
        
        logger.info("YandexGPTService инициализирован")

    async def ask(
        self,
        prompt: str,
        system_prompt: str = "Ты дружелюбный и умный помощник. Отвечай кратко и по делу.",
        temperature: float = 0.6,
        max_tokens: int = 1000,
    ) -> str:
        """
        Отправляет запрос в Yandex GPT и возвращает текст ответа.
        
        Args:
            prompt: Сообщение от пользователя
            system_prompt: Указание поведения для модели (необязательно)
            temperature: Креативность (0.0 — строго, 1.0 — креативно)
            max_tokens: Максимум токенов в ответе
            
        Returns:
            Ответ от GPT или сообщение об ошибке
        """
        data = {
            "modelUri": self._model_uri,
            "completionOptions": {
                "temperature": temperature,
                "maxTokens": str(max_tokens)
            },
            "messages": [
                {"role": "system", "text": system_prompt},
                {"role": "user", "text": prompt}
            ]
        }

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    self._base_url,
                    headers=self._headers,
                    json=data,
                )
                response.raise_for_status()
                result = response.json()
                
                # Возвращаем текст ответа
                return result["result"]["alternatives"][0]["message"]["text"].strip()
        
        except httpx.TimeoutException:
            logger.error("Время ожидания ответа от Yandex GPT истекло")
            return "❌ Время ожидания ответа от Yandex GPT истекло. Попробуйте позже."
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP ошибка при запросе к Yandex GPT: {e.response.status_code} - {e.response.text}")
            return f"❌ Ошибка связи с Yandex GPT: HTTP {e.response.status_code}"
        except httpx.RequestError as e:
            logger.error(f"Ошибка запроса к Yandex GPT: {e}")
            return f"❌ Ошибка связи с Yandex GPT: {str(e)}"
        except KeyError as e:
            logger.error(f"Ошибка обработки ответа от Yandex GPT: {e}")
            return "❌ Ошибка обработки ответа от Yandex GPT. Неверный формат ответа."
        except Exception as e:
            logger.exception(f"Неожиданная ошибка при работе с Yandex GPT: {e}")
            return f"❌ Ошибка обработки ответа: {str(e)}"

    async def close(self) -> None:
        """Закрытие сервиса (если требуется)"""
        pass

