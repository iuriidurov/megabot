"""Сервис для работы с Flux 1.1 Pro через CometAPI"""
from __future__ import annotations

import asyncio
import json
from typing import Optional

import httpx
from loguru import logger

from ..config import settings


class CometAPITimeoutError(TimeoutError):
    """Исключение для таймаута генерации через CometAPI"""
    def __init__(self, prediction_id: str) -> None:
        super().__init__("CometAPI generation timed out")
        self.prediction_id = prediction_id


class CometAPIService:
    """Сервис для генерации изображений через CometAPI (Flux 1.1 Pro)"""
    BASE_URL = "https://api.cometapi.com"
    MODEL_NAME = "black-forest-labs/flux-1.1-pro"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.comet_api_key
        if not self._api_key:
            raise RuntimeError("CometAPI key (COMET_API_KEY) не задан.")
        
        self._headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=180, headers=self._headers)
        logger.info("CometAPIService инициализирован")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    def _normalize_aspect_ratio(self, aspect_ratio: str) -> str:
        """Нормализует соотношение сторон для Flux 1.1 Pro"""
        # Flux 1.1 Pro поддерживает: square, portrait, landscape
        ratio_map = {
            "1:1": "square",
            "4:3": "portrait",
            "3:4": "portrait",
            "16:9": "landscape",
            "9:16": "portrait",
            "21:9": "landscape",
            "3:2": "landscape",
            "2:3": "portrait",
        }
        return ratio_map.get(aspect_ratio, "square")

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: str = "1:1",
        output_format: str = "png",
        num_outputs: int = 1,
    ) -> str:
        """
        Генерирует изображение через CometAPI используя Flux 1.1 Pro.
        
        Args:
            prompt: Текст промпта для генерации
            aspect_ratio: Соотношение сторон (1:1, 4:3, 3:4, 16:9, 9:16, и т.д.)
            output_format: Формат выходного изображения (png, jpg, webp)
            num_outputs: Количество изображений для генерации
            
        Returns:
            URL сгенерированного изображения
            
        Raises:
            RuntimeError: При ошибке генерации
            CometAPITimeoutError: При таймауте генерации
        """
        # CometAPI использует формат Replicate API для моделей
        # Endpoint для Replicate моделей через CometAPI
        url = f"{self.BASE_URL}/replicate/v1/predictions"
        
        # Базовый payload с промптом
        # Flux 1.1 Pro может поддерживать дополнительные параметры, но начнем с базового варианта
        input_data = {
            "prompt": prompt,
        }
        
        # Добавляем aspect_ratio, если он поддерживается
        # Flux 1.1 Pro может использовать aspect_ratio в формате "1:1", "16:9" и т.д.
        if aspect_ratio:
            # Пробуем передать aspect_ratio в исходном формате (например, "1:1")
            input_data["aspect_ratio"] = aspect_ratio
        
        payload = {
            "model": self.MODEL_NAME,
            "input": input_data,
        }

        logger.info(f"Запуск генерации Flux 1.1 Pro через CometAPI")
        logger.info(f"Модель: {self.MODEL_NAME}")
        logger.info(f"Промпт: {prompt}")
        logger.info(f"Параметры: {payload}")

        try:
            logger.info("Отправка запроса на создание предсказания...")
            create_response = await self._client.post(url, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание: {create_data}")
            
            prediction_id = create_data.get("id")
            if not prediction_id:
                logger.error(f"CometAPI не вернул prediction_id: {create_data}")
                raise RuntimeError("CometAPI не вернул ID предсказания")
            
            logger.info(f"Prediction ID: {prediction_id}")
            
            # Используем URL из ответа, но заменяем домен и путь на CometAPI
            urls = create_data.get("urls", {})
            replicate_url = urls.get("get")
            if replicate_url:
                # Заменяем домен Replicate на CometAPI и добавляем /replicate в путь
                # Например: https://api.replicate.com/v1/predictions/... -> https://api.cometapi.com/replicate/v1/predictions/...
                status_url = replicate_url.replace("https://api.replicate.com/v1", f"{self.BASE_URL}/replicate/v1")
                logger.info(f"Используем URL из ответа (с заменой): {replicate_url} -> {status_url}")
            else:
                # Если URL нет в ответе, строим его для CometAPI
                status_url = f"{self.BASE_URL}/replicate/v1/predictions/{prediction_id}"
                logger.info(f"Строим status URL: {status_url}")
            
            max_attempts = 90  # 90 попыток * 2 секунды = 3 минуты
            for attempt in range(max_attempts):
                await asyncio.sleep(2)
                
                logger.info(f"Проверка статуса, попытка {attempt + 1}/{max_attempts}...")
                status_response = await self._client.get(status_url)
                status_response.raise_for_status()
                status_data = status_response.json()
                
                status = status_data.get("status")
                logger.info(f"Попытка {attempt + 1}/{max_attempts}, статус: {status}")
                
                # Логируем полный ответ для отладки
                if attempt % 10 == 0:  # Каждые 10 попыток
                    logger.debug(f"Полный ответ статуса: {status_data}")
                
                if status == "succeeded":
                    output = status_data.get("output")
                    if not output:
                        logger.error(f"CometAPI вернул успешный статус, но нет output: {status_data}")
                        raise RuntimeError("CometAPI вернул успешный статус, но нет результата")
                    
                    # Output может быть списком URL или одним URL
                    if isinstance(output, list):
                        if not output:
                            raise RuntimeError("CometAPI вернул пустой список результатов")
                        image_url = output[0]
                    else:
                        image_url = output
                    
                    logger.info(f"Генерация завершена успешно: {image_url}")
                    return image_url
                
                if status == "failed":
                    error = status_data.get("error", "Неизвестная ошибка")
                    logger.error(f"CometAPI вернул ошибку: {error}")
                    raise RuntimeError(f"Ошибка генерации через CometAPI: {error}")
                
                if status in {"canceled", "cancelled"}:
                    logger.error(f"Генерация отменена: {status_data}")
                    raise RuntimeError("Генерация была отменена")
            
            # Таймаут
            logger.warning(f"Таймаут генерации для prediction_id: {prediction_id}")
            raise CometAPITimeoutError(prediction_id)
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка CometAPI {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                error_msg = error_data.get("error", {}).get("message", error_text)
            except Exception:
                error_msg = error_text
            raise RuntimeError(f"Ошибка CometAPI: {error_msg}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к CometAPI: {}", exc)
            raise RuntimeError(f"Ошибка подключения к CometAPI: {exc}") from exc
        except CometAPITimeoutError:
            raise
        except Exception as exc:
            logger.exception("Неожиданная ошибка CometAPI: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка CometAPI: {exc}") from exc

    async def fetch_status(self, prediction_id: str) -> dict:
        """
        Получает статус генерации по prediction_id.
        
        Args:
            prediction_id: ID предсказания
            
        Returns:
            Словарь со статусом и данными генерации
        """
        status_url = f"{self.BASE_URL}/replicate/v1/predictions/{prediction_id}"
        
        try:
            status_response = await self._client.get(status_url)
            status_response.raise_for_status()
            status_data = status_response.json()
            
            return status_data
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка при получении статуса {exc.response.status_code}: {error_text}")
            raise RuntimeError(f"Ошибка получения статуса: {error_text}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса статуса к CometAPI: {}", exc)
            raise RuntimeError(f"Ошибка подключения к CometAPI: {exc}") from exc

