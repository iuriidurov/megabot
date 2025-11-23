"""Сервис для работы с Google Custom Search API"""
from __future__ import annotations

from typing import Optional

import httpx
from loguru import logger

from ..config import settings


class GoogleSearchService:
    """Сервис для поиска в интернете через Google Custom Search API"""
    BASE_URL = "https://www.googleapis.com/customsearch/v1"

    def __init__(self, api_key: Optional[str] = None, search_engine_id: Optional[str] = None) -> None:
        self._api_key = api_key or settings.google_api_key
        self._search_engine_id = search_engine_id or settings.google_search_engine_id
        
        if not self._api_key:
            raise RuntimeError("Google API key (GOOGLE_API_KEY) не задан.")
        if not self._search_engine_id:
            raise RuntimeError("Google Search Engine ID (GOOGLE_SEARCH_ENGINE_ID) не задан.")
        
        self._client = httpx.AsyncClient(timeout=30)
        logger.info("GoogleSearchService инициализирован")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def search(
        self,
        query: str,
        num_results: int = 10,
        language: str = "ru",
    ) -> list[dict]:
        """
        Выполняет поиск в интернете через Google Custom Search API.
        
        Args:
            query: Поисковый запрос
            num_results: Количество результатов (1-10, по умолчанию 10)
            language: Язык поиска (ru, en и т.д., по умолчанию ru)
            
        Returns:
            Список словарей с результатами поиска, каждый содержит:
            - title: Заголовок
            - link: URL страницы
            - snippet: Краткое описание
            - displayLink: Отображаемый домен
            
        Raises:
            RuntimeError: При ошибке поиска
        """
        if not (1 <= num_results <= 10):
            num_results = 10
        
        params = {
            "key": self._api_key,
            "cx": self._search_engine_id,
            "q": query,
            "num": num_results,
            "lr": f"lang_{language}",
        }
        
        logger.info(f"Выполнение поиска Google: {query}")
        logger.debug(f"Параметры: {params}")
        
        try:
            response = await self._client.get(self.BASE_URL, params=params)
            response.raise_for_status()
            data = response.json()
            
            logger.debug(f"Ответ Google Search API: {data}")
            
            # Проверяем наличие ошибок
            if "error" in data:
                error = data["error"]
                error_message = error.get("message", "Неизвестная ошибка")
                error_code = error.get("code", "unknown")
                logger.error(f"Google Search API вернул ошибку: {error_code} - {error_message}")
                raise RuntimeError(f"Ошибка Google Search API: {error_message}")
            
            # Извлекаем результаты
            items = data.get("searchInformation", {}).get("totalResults", "0")
            logger.info(f"Найдено результатов: {items}")
            
            results = data.get("items", [])
            
            # Форматируем результаты
            formatted_results = []
            for item in results:
                formatted_results.append({
                    "title": item.get("title", "Без названия"),
                    "link": item.get("link", ""),
                    "snippet": item.get("snippet", "Нет описания"),
                    "displayLink": item.get("displayLink", ""),
                })
            
            logger.info(f"Возвращаем {len(formatted_results)} результатов")
            return formatted_results
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка Google Search API {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                error_message = error_data.get("error", {}).get("message", error_text)
            except Exception:
                error_message = error_text
            raise RuntimeError(f"Ошибка Google Search API: {error_message}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к Google Search API: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Google Search API: {exc}") from exc
        except Exception as exc:
            logger.exception("Неожиданная ошибка Google Search API: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Google Search API: {exc}") from exc

