"""Сервис для работы с Flux 1.1 Pro через Replicate API"""
from __future__ import annotations

import asyncio
from typing import Optional

import httpx
from loguru import logger

from ..config import settings


class FluxReplicateTimeoutError(TimeoutError):
    """Исключение для таймаута генерации через Replicate"""
    def __init__(self, prediction_id: str) -> None:
        super().__init__("Flux 1.1 Pro generation timed out")
        self.prediction_id = prediction_id


class FluxReplicateService:
    """Сервис для генерации изображений через Replicate API (Flux 1.1 Pro)"""
    BASE_URL = "https://api.replicate.com"
    MODEL_NAME = "black-forest-labs/flux-1.1-pro"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.replicate_api_key
        if not self._api_key:
            raise RuntimeError("Replicate API key (REPLICATE_API_KEY) не задан.")
        
        self._headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=180, headers=self._headers)
        logger.info("FluxReplicateService инициализирован")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: str = "1:1",
        output_format: str = "webp",
        output_quality: int = 80,
        safety_tolerance: int = 2,
        prompt_upsampling: bool = True,
    ) -> str:
        """
        Генерирует изображение через Replicate API используя Flux 1.1 Pro.
        
        Args:
            prompt: Текст промпта для генерации
            aspect_ratio: Соотношение сторон (1:1, 4:3, 3:4, 16:9, 9:16, и т.д.)
            output_format: Формат выходного изображения (png, jpg, webp). По умолчанию webp
            output_quality: Качество при сохранении изображений (0-100). По умолчанию 80
            safety_tolerance: Уровень безопасности (1-6, где 1 самый строгий, 6 самый разрешающий). По умолчанию 2
            prompt_upsampling: Автоматически улучшать промпт для более креативной генерации. По умолчанию True
            
        Returns:
            URL сгенерированного изображения
            
        Raises:
            RuntimeError: При ошибке генерации
            FluxReplicateTimeoutError: При таймауте генерации
        """
        # Используем endpoint для моделей - автоматически использует последнюю версию
        url = f"{self.BASE_URL}/v1/models/{self.MODEL_NAME}/predictions"
        
        # Flux 1.1 Pro поддерживает все эти параметры для лучшего качества
        input_data = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "output_format": output_format,
            "output_quality": output_quality,
            "safety_tolerance": safety_tolerance,
            "prompt_upsampling": prompt_upsampling,
        }
        
        # Для endpoint моделей нужен только input, версия определяется автоматически
        payload = {
            "input": input_data,
        }

        logger.info(f"Запуск генерации Flux 1.1 Pro через Replicate")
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
                logger.error(f"Replicate не вернул prediction_id: {create_data}")
                raise RuntimeError("Replicate не вернул ID предсказания")
            
            logger.info(f"Prediction ID: {prediction_id}")
            
            # Используем URL из ответа для проверки статуса
            urls = create_data.get("urls", {})
            status_url = urls.get("get")
            if not status_url:
                # Если URL нет в ответе, строим его
                status_url = f"{self.BASE_URL}/v1/predictions/{prediction_id}"
            
            logger.info(f"Используем status URL: {status_url}")
            
            max_attempts = 90  # 90 попыток * 2 секунды = 3 минуты
            for attempt in range(max_attempts):
                await asyncio.sleep(2)
                
                logger.info(f"Проверка статуса, попытка {attempt + 1}/{max_attempts}...")
                status_response = await self._client.get(status_url)
                status_response.raise_for_status()
                status_data = status_response.json()
                
                status = status_data.get("status")
                logger.info(f"Попытка {attempt + 1}/{max_attempts}, статус: {status}")
                
                # Логируем полный ответ для отладки каждые 10 попыток
                if attempt % 10 == 0:
                    logger.debug(f"Полный ответ статуса: {status_data}")
                
                if status == "succeeded":
                    output = status_data.get("output")
                    if not output:
                        logger.error(f"Replicate вернул успешный статус, но нет output: {status_data}")
                        raise RuntimeError("Replicate вернул успешный статус, но нет результата")
                    
                    # Output может быть списком URL или одним URL
                    if isinstance(output, list):
                        if not output:
                            raise RuntimeError("Replicate вернул пустой список результатов")
                        image_url = output[0]
                    else:
                        image_url = output
                    
                    logger.info(f"Генерация завершена успешно: {image_url}")
                    return image_url
                
                if status == "failed":
                    error = status_data.get("error", "Неизвестная ошибка")
                    logger.error(f"Replicate вернул ошибку: {error}")
                    raise RuntimeError(f"Ошибка генерации через Replicate: {error}")
                
                if status in {"canceled", "cancelled"}:
                    logger.error(f"Генерация отменена: {status_data}")
                    raise RuntimeError("Генерация была отменена")
            
            # Таймаут
            logger.warning(f"Таймаут генерации для prediction_id: {prediction_id}")
            raise FluxReplicateTimeoutError(prediction_id)
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка Replicate {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                error_msg = error_data.get("error", {}).get("message", error_text) if isinstance(error_data.get("error"), dict) else error_data.get("detail", error_text)
            except Exception:
                error_msg = error_text
            raise RuntimeError(f"Ошибка Replicate: {error_msg}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к Replicate: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Replicate: {exc}") from exc
        except FluxReplicateTimeoutError:
            raise
        except Exception as exc:
            logger.exception("Неожиданная ошибка Replicate: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Replicate: {exc}") from exc

    async def fetch_status(self, prediction_id: str) -> dict:
        """
        Получает статус генерации по prediction_id.
        
        Args:
            prediction_id: ID предсказания
            
        Returns:
            Словарь со статусом и данными генерации
        """
        status_url = f"{self.BASE_URL}/v1/predictions/{prediction_id}"
        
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
            logger.exception("Ошибка запроса статуса к Replicate: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Replicate: {exc}") from exc

