"""Сервис для работы с Sora 2 через Kie.ai API"""
from __future__ import annotations

import asyncio
import json
from typing import Optional, List

import httpx
from loguru import logger

from ..config import settings


class Sora2TimeoutError(TimeoutError):
    """Исключение для таймаута генерации видео Sora 2"""
    def __init__(self, task_id: str) -> None:
        super().__init__("Sora 2 video generation timed out")
        self.task_id = task_id


class Sora2Service:
    """Сервис для генерации видео через Kie.ai API (Sora 2)"""
    CREATE_TASK_URL = "https://api.kie.ai/api/v1/jobs/createTask"
    STATUS_URL = "https://api.kie.ai/api/v1/jobs/recordInfo"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.kie_api_key
        if not self._api_key:
            raise RuntimeError("Kie.ai API key (KIE_API_KEY) не задан.")
        
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=300, headers=headers)
        logger.info("Sora2Service инициализирован с Kie.ai API")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def generate_text_to_video(
        self,
        prompt: str,
        model: str = "sora-2-text-to-video",
        aspect_ratio: str = "landscape",
        n_frames: str = "10",
        remove_watermark: bool = True,
    ) -> str:
        """
        Генерирует видео из текста через Sora 2.
        
        Args:
            prompt: Текст промпта для генерации видео
            model: Модель (sora-2-text-to-video или sora-2-pro-text-to-video)
            aspect_ratio: Соотношение сторон (portrait или landscape)
            n_frames: Длительность видео (10 или 15 секунд)
            remove_watermark: Удалять ли водяной знак
            
        Returns:
            taskId для отслеживания статуса генерации
        """
        input_data = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "n_frames": n_frames,
            "remove_watermark": remove_watermark,
        }
        
        # Для Pro модели добавляем параметр size
        if model == "sora-2-pro-text-to-video":
            input_data["size"] = "high"  # standard или high
        
        payload = {
            "model": model,
            "input": input_data,
        }
        
        logger.info(f"Запуск генерации Sora 2 Text-to-Video через Kie.ai")
        logger.info(f"Модель: {model}")
        logger.info(f"Промпт: {prompt}")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def generate_image_to_video(
        self,
        prompt: str,
        image_urls: List[str],
        model: str = "sora-2-image-to-video",
        aspect_ratio: str = "landscape",
        n_frames: str = "10",
        remove_watermark: bool = True,
    ) -> str:
        """
        Генерирует видео из изображения через Sora 2.
        
        Args:
            prompt: Текст промпта для генерации видео
            image_urls: Список URL изображений
            model: Модель (sora-2-image-to-video или sora-2-pro-image-to-video)
            aspect_ratio: Соотношение сторон (portrait или landscape)
            n_frames: Длительность видео (10 или 15 секунд)
            remove_watermark: Удалять ли водяной знак
            
        Returns:
            taskId для отслеживания статуса генерации
        """
        input_data = {
            "prompt": prompt,
            "image_urls": image_urls,
            "aspect_ratio": aspect_ratio,
            "n_frames": n_frames,
            "remove_watermark": remove_watermark,
        }
        
        # Для Pro модели добавляем параметр size
        if model == "sora-2-pro-image-to-video":
            input_data["size"] = "standard"  # standard или high
        
        payload = {
            "model": model,
            "input": input_data,
        }
        
        logger.info(f"Запуск генерации Sora 2 Image-to-Video через Kie.ai")
        logger.info(f"Модель: {model}")
        logger.info(f"Промпт: {prompt}")
        logger.info(f"Изображения: {image_urls}")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def remix_video(
        self,
        task_id: str,
        prompt: str,
        aspect_ratio: str = "portrait",
        n_frames: str = "10",
        size: str = "standard",
        model: str = "sora2",
        remove_watermark: bool = True,
    ) -> str:
        """
        Ремиксует существующее видео Sora 2.
        
        Args:
            task_id: Task ID оригинального видео Sora 2 (должен быть из последних 6 часов)
            prompt: Описание того, как нужно ремиксовать видео
            aspect_ratio: Соотношение сторон (portrait или landscape)
            n_frames: Длительность видео (10 или 15 секунд)
            size: Качество (standard или high)
            model: Модель для ремикса (sora2 или sora2pro)
            remove_watermark: Удалять ли водяной знак
            
        Returns:
            taskId для отслеживания статуса генерации
        """
        input_data = {
            "task_id": task_id,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "n_frames": n_frames,
            "size": size,
            "model": model,
            "remove_watermark": remove_watermark,
        }
        
        payload = {
            "model": "sora2-remix",
            "input": input_data,
        }
        
        logger.info(f"Запуск ремикса Sora 2 через Kie.ai")
        logger.info(f"Оригинальный task_id: {task_id}")
        logger.info(f"Промпт ремикса: {prompt}")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def remove_watermark(
        self,
        video_url: str,
    ) -> str:
        """
        Удаляет водяной знак с видео Sora 2.
        
        Args:
            video_url: URL видео с sora.chatgpt.com
            
        Returns:
            taskId для отслеживания статуса генерации
        """
        input_data = {
            "video_url": video_url,
        }
        
        payload = {
            "model": "sora-watermark-remover",
            "input": input_data,
        }
        
        logger.info(f"Запуск удаления водяного знака Sora 2 через Kie.ai")
        logger.info(f"URL видео: {video_url}")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def generate_storyboard(
        self,
        n_frames: str = "15",
        image_urls: Optional[List[str]] = None,
        aspect_ratio: str = "landscape",
    ) -> str:
        """
        Генерирует storyboard через Sora 2 Pro.
        
        Args:
            n_frames: Длительность видео (10, 15 или 25 секунд)
            image_urls: Опциональный список URL изображений
            aspect_ratio: Соотношение сторон (portrait или landscape)
            
        Returns:
            taskId для отслеживания статуса генерации
        """
        input_data = {
            "n_frames": n_frames,
            "aspect_ratio": aspect_ratio,
        }
        
        if image_urls:
            input_data["image_urls"] = image_urls
        
        payload = {
            "model": "sora-2-pro-storyboard",
            "input": input_data,
        }
        
        logger.info(f"Запуск генерации Sora 2 Pro Storyboard через Kie.ai")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def _create_task(self, payload: dict) -> str:
        """Создает задачу генерации через Kie.ai API"""
        try:
            logger.info("Отправка запроса на создание задачи...")
            create_response = await self._client.post(self.CREATE_TASK_URL, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание: {create_data}")
            
            code = create_data.get("code")
            if code != 200:
                msg = create_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Kie.ai вернул ошибку: code={code}, msg={msg}")
                raise RuntimeError(f"Ошибка создания задачи Sora 2: {msg}")
            
            data = create_data.get("data", {})
            task_id = data.get("taskId")
            if not task_id:
                logger.error(f"Kie.ai не вернул taskId: {create_data}")
                raise RuntimeError("Kie.ai не вернул ID задачи")
            
            logger.info(f"Task ID: {task_id}")
            return task_id
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка Kie.ai {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                msg = error_data.get("msg", error_text)
            except Exception:
                msg = error_text
            raise RuntimeError(f"Ошибка Kie.ai: {msg}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к Kie.ai: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Kie.ai: {exc}") from exc
        except Exception as exc:
            logger.exception("Неожиданная ошибка Kie.ai: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Kie.ai: {exc}") from exc

    async def get_task_status(self, task_id: str) -> dict:
        """
        Получает статус задачи по task_id.
        
        Args:
            task_id: ID задачи
            
        Returns:
            Словарь со статусом и данными задачи
        """
        try:
            status_response = await self._client.get(
                self.STATUS_URL,
                params={"taskId": task_id}
            )
            status_response.raise_for_status()
            status_data = status_response.json()
            
            logger.info(f"Полный ответ от Kie.ai для task_id {task_id}: {status_data}")
            
            return status_data
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка при получении статуса {exc.response.status_code}: {error_text}")
            raise RuntimeError(f"Ошибка получения статуса: {error_text}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса статуса к Kie.ai: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Kie.ai: {exc}") from exc

    async def wait_for_video(
        self,
        task_id: str,
        max_attempts: int = 180,
        check_interval: int = 10,
    ) -> str:
        """
        Ожидает завершения генерации видео.
        
        Args:
            task_id: ID задачи
            max_attempts: Максимальное количество попыток проверки
            check_interval: Интервал между проверками в секундах
            
        Returns:
            URL готового видео
            
        Raises:
            Sora2TimeoutError: При таймауте генерации
            RuntimeError: При ошибке генерации
        """
        logger.info(f"Ожидание завершения генерации видео, task_id: {task_id}")
        
        for attempt in range(max_attempts):
            await asyncio.sleep(check_interval)
            
            logger.info(f"Проверка статуса, попытка {attempt + 1}/{max_attempts}...")
            status_data = await self.get_task_status(task_id)
            
            logger.debug(f"Полный ответ от Kie.ai: {status_data}")
            
            code = status_data.get("code")
            if code != 200:
                msg = status_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Ошибка получения статуса: code={code}, msg={msg}")
                raise RuntimeError(f"Ошибка получения статуса: {msg}")
            
            data = status_data.get("data", {})
            if not data:
                data = status_data
            
            state = data.get("state")
            
            logger.info(f"Попытка {attempt + 1}/{max_attempts}, state: {state}")
            logger.debug(f"Данные из ответа: {data}")
            
            if state == "success":
                result_json = data.get("resultJson")
                if not result_json:
                    logger.error(f"Sora 2 вернул успешный статус, но нет resultJson: {status_data}")
                    raise RuntimeError("Sora 2 вернул успешный статус, но нет результата")
                
                try:
                    result = json.loads(result_json)
                    result_urls = result.get("resultUrls", [])
                    if not result_urls:
                        logger.error(f"Sora 2 вернул успешный статус, но нет resultUrls: {result}")
                        raise RuntimeError("Sora 2 вернул успешный статус, но нет URL видео")
                    
                    video_url = result_urls[0] if isinstance(result_urls, list) else result_urls
                    logger.info(f"✅ Генерация видео завершена успешно: {video_url}")
                    return video_url
                except (json.JSONDecodeError, TypeError) as e:
                    logger.error(f"Ошибка парсинга resultJson: {e}, resultJson: {result_json}")
                    raise RuntimeError(f"Ошибка парсинга результата: {e}")
            
            if state == "fail":
                fail_msg = data.get("failMsg", "Неизвестная ошибка")
                fail_code = data.get("failCode")
                logger.error(f"Sora 2 вернул ошибку: failCode={fail_code}, failMsg={fail_msg}")
                raise RuntimeError(f"Ошибка генерации видео через Sora 2: {fail_msg}")
            
            if state in {"waiting", "processing"}:
                logger.debug(f"Генерация в процессе (state={state}), продолжаем ожидание...")
                continue
        
        logger.warning(f"Таймаут генерации видео для task_id: {task_id}")
        raise Sora2TimeoutError(task_id)

