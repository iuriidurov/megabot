"""Сервис для работы с Flux Kontext Pro через Replicate API"""
from __future__ import annotations

import asyncio
from typing import Optional

import httpx
from loguru import logger

from ..config import settings


class FluxKontextTimeoutError(TimeoutError):
    """Исключение для таймаута редактирования через Replicate"""
    def __init__(self, prediction_id: str) -> None:
        super().__init__("Flux Kontext Pro editing timed out")
        self.prediction_id = prediction_id


class FluxKontextService:
    """Сервис для редактирования изображений через Replicate API (Flux Kontext Pro)"""
    BASE_URL = "https://api.replicate.com"
    MODEL_NAME = "black-forest-labs/flux-kontext-pro"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.replicate_api_key
        if not self._api_key:
            raise RuntimeError("Replicate API key (REPLICATE_API_KEY) не задан.")
        
        self._headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=180, headers=self._headers)
        logger.info("FluxKontextService инициализирован")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def edit_image(
        self,
        image_url: str,
        prompt: str,
        guidance_scale: float = 3.5,
        num_inference_steps: int = 28,
    ) -> str:
        """
        Редактирует изображение через Replicate API используя Flux Kontext Pro.
        """
        input_data = {
            "image": image_url,
            "prompt": prompt,
            "guidance_scale": guidance_scale,
            "num_inference_steps": num_inference_steps,
        }
        logger.info("Запуск редактирования Flux Kontext Pro через Replicate")
        logger.info(f"Модель: {self.MODEL_NAME}")
        logger.info(f"Изображение: {image_url}")
        logger.info(f"Промпт: {prompt}")
        return await self.run_app_single_output(self.MODEL_NAME, input_data)

    async def run_app_single_output(self, model_name: str, input_data: dict) -> str:
        """
        Запускает любую Flux / Flux Kontext модель Replicate и возвращает один URL результата.
        Используется для Flux Kontext Pro и приложений FLUX Kontext apps.
        """
        results = await self.run_app_multi_output(model_name, input_data)
        if not results:
            raise RuntimeError("Replicate вернул пустой результат")
        return results[0]

    async def run_app_multi_output(self, model_name: str, input_data: dict) -> list[str]:
        """
        Запускает модель Replicate и возвращает список URL результатов.
        Поддерживает как одиночный URL, так и массив URL в поле `output`.
        """
        # Используем endpoint для моделей - автоматически использует последнюю версию
        url = f"{self.BASE_URL}/v1/models/{model_name}/predictions"

        payload = {"input": input_data}

        logger.info(f"Запуск Replicate модели: {model_name}")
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
            status_url = urls.get("get") or f"{self.BASE_URL}/v1/predictions/{prediction_id}"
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
                        urls_out = [str(item) for item in output]
                    else:
                        urls_out = [str(output)]

                    logger.info(f"Генерация завершена успешно: {urls_out}")
                    return urls_out

                if status == "failed":
                    error = status_data.get("error", "Неизвестная ошибка")
                    logger.error(f"Replicate вернул ошибку: {error}")
                    raise RuntimeError(f"Ошибка генерации через Replicate: {error}")

                if status in {"canceled", "cancelled"}:
                    logger.error(f"Предсказание отменено: {status_data}")
                    raise RuntimeError("Предсказание было отменено")

            # Таймаут
            logger.warning(f"Таймаут генерации для prediction_id: {prediction_id}")
            raise FluxKontextTimeoutError(prediction_id)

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
        except FluxKontextTimeoutError:
            raise
        except Exception as exc:
            logger.exception("Неожиданная ошибка Replicate: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Replicate: {exc}") from exc

    async def fetch_status(self, prediction_id: str) -> dict:
        """
        Получает статус редактирования по prediction_id.
        
        Args:
            prediction_id: ID предсказания
            
        Returns:
            Словарь со статусом и данными редактирования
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

