"""Сервис для работы с Suno через Kie.ai API"""
from __future__ import annotations

import asyncio
import json
from typing import Optional, List

import httpx
from loguru import logger

from ..config import settings


class SunoTimeoutError(TimeoutError):
    """Исключение для таймаута генерации музыки Suno"""
    def __init__(self, task_id: str) -> None:
        super().__init__("Suno music generation timed out")
        self.task_id = task_id


class SunoService:
    """Сервис для генерации музыки через Kie.ai API (Suno)"""
    GENERATE_URL = "https://api.kie.ai/api/v1/generate"
    UPLOAD_COVER_URL = "https://api.kie.ai/api/v1/generate/upload-cover"
    STATUS_URL = "https://api.kie.ai/api/v1/generate/record-info"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.kie_api_key
        if not self._api_key:
            raise RuntimeError("Kie.ai API key (KIE_API_KEY) не задан.")
        
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=300, headers=headers)
        logger.info("SunoService инициализирован с Kie.ai API")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def generate_music(
        self,
        prompt: str,
        model: str = "V3_5",
        custom_mode: bool = False,
        instrumental: bool = False,
        style: Optional[str] = None,
        title: Optional[str] = None,
        tags: Optional[str] = None,
        vocal_gender: Optional[str] = None,
        negative_tags: Optional[str] = None,
    ) -> str:
        """
        Генерирует музыку через Suno API.
        
        Args:
            prompt: Текст промпта для генерации музыки (текст песни для custom_mode)
            model: Модель (V3_5, V4, V4_5, V4_5PLUS, V5). По умолчанию V3_5
            custom_mode: Режим кастомизации (True - расширенный, False - простой)
            instrumental: True - только инструментальная музыка, False - с вокалом
            style: Стиль музыки (только для custom_mode)
            title: Название трека (только для custom_mode)
            tags: Теги для трека (только для custom_mode)
            vocal_gender: Пол вокала ('m' для мужского, 'f' для женского, только для custom_mode)
            negative_tags: Стили для исключения (только для custom_mode)
            
        Returns:
            taskId для отслеживания статуса генерации
            
        Raises:
            RuntimeError: При ошибке создания задачи
        """
        payload = {
            "prompt": prompt,
            "model": model,
            "customMode": custom_mode,
            "instrumental": instrumental,
            "callBackUrl": "https://your-app.com/callback",  # Обязательный параметр, но мы используем polling вместо webhook
        }
        
        if custom_mode:
            if style:
                payload["style"] = style
            if title:
                payload["title"] = title
            if tags:
                payload["tags"] = tags
            if vocal_gender:
                payload["vocalGender"] = vocal_gender
            if negative_tags:
                payload["negativeTags"] = negative_tags

        logger.info(f"Запуск генерации музыки Suno через Kie.ai")
        logger.info(f"Модель: {model}")
        logger.info(f"Режим: {'Custom' if custom_mode else 'Simple'}")
        logger.info(f"Инструментальная: {instrumental}")
        logger.info(f"Промпт: {prompt}")
        logger.debug(f"Параметры: {payload}")

        try:
            logger.info("Отправка запроса на создание задачи генерации музыки...")
            create_response = await self._client.post(self.GENERATE_URL, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание: {create_data}")
            
            code = create_data.get("code")
            if code != 200:
                msg = create_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Suno API вернул ошибку: {code} - {msg}")
                raise RuntimeError(f"Ошибка Suno API: {msg}")
            
            task_id = create_data.get("data", {}).get("taskId")
            if not task_id:
                logger.error(f"Suno не вернул taskId: {create_data}")
                raise RuntimeError("Suno не вернул ID задачи")
            
            logger.info(f"Task ID: {task_id}")
            return task_id
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка Suno API {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                error_msg = error_data.get("msg", error_text)
            except Exception:
                error_msg = error_text
            raise RuntimeError(f"Ошибка Suno API: {error_msg}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к Suno API: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Suno API: {exc}") from exc
        except Exception as exc:
            logger.exception("Неожиданная ошибка Suno API: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Suno API: {exc}") from exc

    async def get_task_status(self, task_id: str) -> dict:
        """
        Получает статус задачи генерации музыки.
        
        Args:
            task_id: ID задачи
            
        Returns:
            Словарь со статусом и данными генерации:
            - status: Статус задачи (SUCCESS, PENDING, FIRST_SUCCESS, etc.)
            - sunoData: Список сгенерированных треков
            - errorMessage: Сообщение об ошибке (если есть)
            
        Raises:
            RuntimeError: При ошибке получения статуса
        """
        url = f"{self.STATUS_URL}?taskId={task_id}"
        
        try:
            response = await self._client.get(url)
            response.raise_for_status()
            data = response.json()
            
            logger.debug(f"Ответ статуса Suno API: {data}")
            
            code = data.get("code")
            if code != 200:
                msg = data.get("msg", "Неизвестная ошибка")
                logger.error(f"Suno API вернул ошибку при проверке статуса: {code} - {msg}")
                raise RuntimeError(f"Ошибка получения статуса: {msg}")
            
            task_data = data.get("data", {})
            return task_data
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка при получении статуса {exc.response.status_code}: {error_text}")
            raise RuntimeError(f"Ошибка получения статуса: {error_text}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса статуса к Suno API: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Suno API: {exc}") from exc

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 60,
        check_interval: int = 10,
    ) -> List[dict]:
        """
        Ожидает завершения генерации музыки и возвращает результаты.
        
        Args:
            task_id: ID задачи
            max_attempts: Максимальное количество попыток проверки
            check_interval: Интервал между проверками в секундах
            
        Returns:
            Список словарей с данными треков:
            - audioUrl: URL аудио файла
            - imageUrl: URL обложки
            - title: Название трека
            - prompt: Промпт
            - duration: Длительность в секундах
            
        Raises:
            SunoTimeoutError: При таймауте ожидания
            RuntimeError: При ошибке генерации
        """
        logger.info(f"Ожидание результата для task_id: {task_id}")
        
        for attempt in range(max_attempts):
            await asyncio.sleep(check_interval)
            
            logger.info(f"Проверка статуса, попытка {attempt + 1}/{max_attempts}...")
            status_data = await self.get_task_status(task_id)
            
            status = status_data.get("status")
            logger.info(f"Попытка {attempt + 1}/{max_attempts}, статус: {status}")
            
            if status == "SUCCESS":
                response_data = status_data.get("response", {})
                suno_data = response_data.get("sunoData", [])
                if suno_data:
                    logger.info(f"Генерация завершена успешно: {len(suno_data)} треков")
                    return suno_data
                else:
                    logger.warning("Статус SUCCESS, но нет данных треков")
                    continue
            
            elif status == "FIRST_SUCCESS":
                response_data = status_data.get("response", {})
                suno_data = response_data.get("sunoData", [])
                # Возвращаем только завершенные треки
                completed_tracks = [track for track in suno_data if track.get("audioUrl")]
                if completed_tracks:
                    logger.info(f"Первый трек готов: {len(completed_tracks)} треков")
                    return completed_tracks
                continue
            
            elif status in {"CREATE_TASK_FAILED", "GENERATE_AUDIO_FAILED", "CALLBACK_EXCEPTION", "SENSITIVE_WORD_ERROR"}:
                error_message = status_data.get("errorMessage", "Неизвестная ошибка")
                logger.error(f"Генерация завершилась с ошибкой: {status} - {error_message}")
                raise RuntimeError(f"Ошибка генерации музыки: {error_message}")
            
            elif status == "TEXT_SUCCESS":
                logger.info("Генерация текста завершена, ожидаем аудио...")
                continue
            
            elif status == "PENDING":
                logger.debug("Задача в процессе...")
                continue
            
            else:
                logger.warning(f"Неизвестный статус: {status}")
                continue
        
        # Таймаут
        logger.warning(f"Таймаут ожидания результата для task_id: {task_id}")
        raise SunoTimeoutError(task_id)

    async def upload_and_cover_audio(
        self,
        upload_url: str,
        model: str = "V3_5",
        custom_mode: bool = True,
        instrumental: bool = False,
        prompt: Optional[str] = None,
        style: Optional[str] = None,
        title: Optional[str] = None,
        vocal_gender: Optional[str] = None,
        negative_tags: Optional[str] = None,
    ) -> str:
        """
        Загружает аудио файл и создает кавер версию в новом стиле.
        
        Args:
            upload_url: Публичный URL аудио файла для загрузки (не более 2 минут)
            model: Модель (V3_5, V4, V4_5, V4_5PLUS, V5). По умолчанию V3_5
            custom_mode: Режим кастомизации (True - расширенный, False - простой)
            instrumental: True - только инструментальная музыка, False - с вокалом
            prompt: Текст песни (обязателен если custom_mode=True и instrumental=False)
            style: Стиль музыки (обязателен если custom_mode=True)
            title: Название трека (обязателен если custom_mode=True)
            vocal_gender: Пол вокала ('m' для мужского, 'f' для женского)
            negative_tags: Стили для исключения
            
        Returns:
            taskId для отслеживания статуса генерации
            
        Raises:
            RuntimeError: При ошибке создания задачи
        """
        payload = {
            "uploadUrl": upload_url,
            "model": model,
            "customMode": custom_mode,
            "instrumental": instrumental,
            "callBackUrl": "https://your-app.com/callback",  # Обязательный параметр, но мы используем polling вместо webhook
        }
        
        if custom_mode:
            if style:
                payload["style"] = style
            if title:
                payload["title"] = title
            if prompt and not instrumental:
                payload["prompt"] = prompt
            if vocal_gender:
                payload["vocalGender"] = vocal_gender
            if negative_tags:
                payload["negativeTags"] = negative_tags
        else:
            if prompt:
                payload["prompt"] = prompt

        logger.info(f"Запуск Upload And Cover Audio через Kie.ai")
        logger.info(f"Модель: {model}")
        logger.info(f"Режим: {'Custom' if custom_mode else 'Simple'}")
        logger.info(f"Инструментальная: {instrumental}")
        logger.info(f"Upload URL: {upload_url}")
        logger.debug(f"Параметры: {payload}")

        try:
            logger.info("Отправка запроса на создание задачи Upload And Cover Audio...")
            create_response = await self._client.post(self.UPLOAD_COVER_URL, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание: {create_data}")
            
            code = create_data.get("code")
            if code != 200:
                msg = create_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Suno API вернул ошибку: {code} - {msg}")
                raise RuntimeError(f"Ошибка Suno API: {msg}")
            
            task_id = create_data.get("data", {}).get("taskId")
            if not task_id:
                logger.error(f"Suno не вернул taskId: {create_data}")
                raise RuntimeError("Suno не вернул ID задачи")
            
            logger.info(f"Task ID: {task_id}")
            return task_id
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка Suno API {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                error_msg = error_data.get("msg", error_text)
            except Exception:
                error_msg = error_text
            raise RuntimeError(f"Ошибка Suno API: {error_msg}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к Suno API: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Suno API: {exc}") from exc
        except Exception as exc:
            logger.exception("Неожиданная ошибка Suno API: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Suno API: {exc}") from exc

