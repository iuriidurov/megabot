"""Сервис для работы с Veo 3.1 через Kie.ai API"""
from __future__ import annotations

import asyncio
import json
from typing import Optional, List

import httpx
from loguru import logger

from ..config import settings


class VeoTimeoutError(TimeoutError):
    """Исключение для таймаута генерации видео Veo 3.1"""
    def __init__(self, task_id: str) -> None:
        super().__init__("Veo 3.1 video generation timed out")
        self.task_id = task_id


class VeoService:
    """Сервис для генерации видео через Kie.ai API (Veo 3.1)"""
    GENERATE_URL = "https://api.kie.ai/api/v1/veo/generate"
    EXTEND_URL = "https://api.kie.ai/api/v1/veo/extend"
    STATUS_URL = "https://api.kie.ai/api/v1/veo/record-info"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.kie_api_key
        if not self._api_key:
            raise RuntimeError("Kie.ai API key (KIE_API_KEY) не задан.")
        
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=300, headers=headers)
        logger.info("VeoService инициализирован с Kie.ai API")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def generate_video(
        self,
        prompt: str,
        model: str = "veo3_fast",
        generation_type: str = "TEXT_2_VIDEO",
        aspect_ratio: str = "16:9",
        image_urls: Optional[List[str]] = None,
        enable_translation: bool = True,
        seeds: Optional[int] = None,
    ) -> str:
        """
        Генерирует видео через Kie.ai API используя Veo 3.1.
        
        Args:
            prompt: Текст промпта для генерации видео
            model: Модель (veo3 или veo3_fast). По умолчанию veo3_fast
            generation_type: Тип генерации (TEXT_2_VIDEO, FIRST_AND_LAST_FRAMES_2_VIDEO, REFERENCE_2_VIDEO)
            aspect_ratio: Соотношение сторон (16:9, 9:16, Auto). По умолчанию 16:9
            image_urls: Список URL изображений для image-to-video режима
            enable_translation: Автоматический перевод промпта на английский. По умолчанию True
            seeds: Случайное зерно (10000-99999) для воспроизводимости
            
        Returns:
            taskId для отслеживания статуса генерации
            
        Raises:
            RuntimeError: При ошибке создания задачи
        """
        payload = {
            "prompt": prompt,
            "model": model,
            "generationType": generation_type,
            "aspectRatio": aspect_ratio,
            "enableTranslation": enable_translation,
        }
        
        if image_urls:
            payload["imageUrls"] = image_urls
        
        if seeds:
            if not (10000 <= seeds <= 99999):
                raise ValueError("seeds должен быть в диапазоне 10000-99999")
            payload["seeds"] = seeds

        logger.info(f"Запуск генерации видео Veo 3.1 через Kie.ai")
        logger.info(f"Модель: {model}")
        logger.info(f"Тип генерации: {generation_type}")
        logger.info(f"Промпт: {prompt}")
        logger.info(f"Параметры: {payload}")

        try:
            logger.info("Отправка запроса на создание задачи генерации видео...")
            create_response = await self._client.post(self.GENERATE_URL, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание: {create_data}")
            
            code = create_data.get("code")
            if code != 200:
                msg = create_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Kie.ai вернул ошибку: code={code}, msg={msg}")
                raise RuntimeError(f"Ошибка создания задачи Veo 3.1: {msg}")
            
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

    async def get_video_status(self, task_id: str) -> dict:
        """
        Получает статус генерации видео по task_id.
        
        Args:
            task_id: ID задачи
            
        Returns:
            Словарь со статусом и данными генерации видео
        """
        try:
            # Используем GET запрос с taskId в query параметрах
            status_response = await self._client.get(
                self.STATUS_URL,
                params={"taskId": task_id}
            )
            status_response.raise_for_status()
            status_data = status_response.json()
            
            # Логируем полный ответ для отладки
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
        max_attempts: int = 180,  # 180 попыток * 10 секунд = 30 минут
        check_interval: int = 10,  # Проверяем каждые 10 секунд
    ) -> str:
        """
        Ожидает завершения генерации видео и возвращает URL.
        
        Args:
            task_id: ID задачи
            max_attempts: Максимальное количество попыток проверки
            check_interval: Интервал между проверками в секундах
            
        Returns:
            URL сгенерированного видео
            
        Raises:
            RuntimeError: При ошибке генерации
            VeoTimeoutError: При таймауте генерации
        """
        logger.info(f"Ожидание завершения генерации видео, task_id: {task_id}")
        
        for attempt in range(max_attempts):
            await asyncio.sleep(check_interval)
            
            logger.info(f"Проверка статуса, попытка {attempt + 1}/{max_attempts}...")
            status_data = await self.get_video_status(task_id)
            
            # Логируем полный ответ для отладки
            logger.debug(f"Полный ответ от Kie.ai: {status_data}")
            
            code = status_data.get("code")
            if code != 200:
                msg = status_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Ошибка получения статуса: code={code}, msg={msg}")
                raise RuntimeError(f"Ошибка получения статуса: {msg}")
            
            # Получаем данные из ответа
            data = status_data.get("data", {})
            if not data:
                # Может быть данные на верхнем уровне
                data = status_data
            
            # Проверяем successFlag (основной индикатор готовности для Veo)
            success_flag = data.get("successFlag", 0)
            
            # Ищем статус в разных возможных полях (для совместимости)
            status = (
                data.get("status") or 
                data.get("state") or 
                data.get("taskStatus") or 
                data.get("task_status") or
                status_data.get("status") or
                status_data.get("state")
            )
            
            logger.info(f"Попытка {attempt + 1}/{max_attempts}, successFlag: {success_flag}, статус: {status}")
            logger.debug(f"Данные из ответа: {data}")
            
            # Если successFlag == 1, видео точно готово, ищем его более тщательно
            video_url = None
            
            # Проверяем info.resultUrls (формат callback согласно документации)
            info = data.get("info", {})
            if info:
                logger.debug(f"Проверяю info: {info}")
                # Проверяем resultUrls в info (callback формат)
                result_urls = info.get("resultUrls") or info.get("result_urls") or []
                if result_urls:
                    video_url = result_urls[0] if isinstance(result_urls, list) and len(result_urls) > 0 else (result_urls if not isinstance(result_urls, list) else None)
                    if video_url:
                        logger.info(f"Видео найдено в info.resultUrls: {video_url}")
                        return video_url
                
                # Проверяем другие возможные поля в info
                video_url = (
                    info.get("videoUrl") or 
                    info.get("video_url") or 
                    info.get("url") or
                    info.get("video")
                )
                if video_url:
                    logger.info(f"Видео найдено в info: {video_url}")
                    return video_url
            
            # Проверяем response.resultUrls (формат polling) - основной способ
            response = data.get("response", {})
            if response:
                logger.debug(f"Проверяю response: {response}")
                # Проверяем resultUrls (список URL видео)
                result_urls = response.get("resultUrls") or response.get("result_urls") or []
                logger.info(f"resultUrls из response: {result_urls}, тип: {type(result_urls)}, длина: {len(result_urls) if isinstance(result_urls, list) else 'N/A'}")
                if result_urls:
                    if isinstance(result_urls, list) and len(result_urls) > 0:
                        video_url = result_urls[0]
                        logger.info(f"Извлечен video_url из списка: {video_url}")
                    elif not isinstance(result_urls, list):
                        video_url = result_urls
                        logger.info(f"Извлечен video_url (не список): {video_url}")
                    else:
                        logger.warning(f"resultUrls пустой список или не список: {result_urls}")
                    
                    if video_url:
                        logger.info(f"✅ Видео найдено в response.resultUrls: {video_url}")
                        return video_url
                    else:
                        logger.warning(f"video_url пустой после извлечения из result_urls: {result_urls}")
                
                # Проверяем другие возможные поля в response
                video_url = (
                    response.get("videoUrl") or 
                    response.get("video_url") or 
                    response.get("url") or
                    response.get("video")
                )
                if video_url:
                    logger.info(f"Видео найдено в response: {video_url}")
                    return video_url
            
            # Проверяем на верхнем уровне data
            if not video_url:
                video_url = (
                    data.get("videoUrl") or 
                    data.get("video_url") or 
                    data.get("url") or
                    data.get("video")
                )
            
            # Список видео на верхнем уровне
            if not video_url:
                videos = data.get("videos") or data.get("videoUrls") or []
                if videos:
                    video_url = videos[0] if isinstance(videos, list) else videos
            
            # Проверяем resultJson (как в Grok) если видео еще не найдено
            if not video_url:
                result_json = data.get("resultJson")
                if result_json:
                    try:
                        result = json.loads(result_json)
                        video_url = result.get("videoUrl") or result.get("video_url") or result.get("url")
                        if not video_url:
                            videos = result.get("videos") or result.get("videoUrls") or []
                            if videos:
                                video_url = videos[0] if isinstance(videos, list) else videos
                        if video_url:
                            logger.info(f"Видео найдено в resultJson: {video_url}")
                            return video_url
                    except (json.JSONDecodeError, TypeError):
                        pass
            
            # Обрабатываем successFlag согласно документации:
            # 0: Generating (продолжаем ждать)
            # 1: Success (видео готово)
            # 2: Failed (ошибка)
            # 3: Generation Failed (ошибка)
            if success_flag == 1:
                # Видео готово, должно быть в response.resultUrls
                if not video_url:
                    logger.error(f"Veo вернул successFlag=1, но нет videoUrl: {status_data}")
                    raise RuntimeError("Veo вернул successFlag=1, но нет URL видео")
                
                logger.info(f"Генерация видео завершена успешно (successFlag=1): {video_url}")
                return video_url
            
            if success_flag == 2 or success_flag == 3:
                # Генерация завершилась с ошибкой
                error_code = data.get("errorCode")
                error_message = data.get("errorMessage") or "Неизвестная ошибка"
                
                logger.error(f"Veo вернул ошибку (successFlag={success_flag}): errorCode={error_code}, errorMessage={error_message}")
                
                # Формируем понятное сообщение об ошибке
                if error_code == 400:
                    user_msg = (
                        "❌ Промпт нарушает политику контента или содержит недопустимые элементы.\n\n"
                        "Возможные причины:\n"
                        "• Промпт нарушает политику контента\n"
                        "• Промпт не на английском языке\n"
                        "• Изображение не прошло проверку безопасности\n"
                        "• Проблемы с доступом к изображению"
                    )
                elif error_code == 500:
                    user_msg = "❌ Внутренняя ошибка сервера. Попробуйте позже."
                elif error_code == 501:
                    user_msg = "❌ Генерация видео завершилась с ошибкой."
                else:
                    user_msg = f"❌ Ошибка генерации видео: {error_message}"
                
                raise RuntimeError(user_msg)
            
            # Проверяем статус для совместимости (если successFlag не установлен)
            if status == "completed" or status == "success":
                if not video_url:
                    logger.error(f"Veo вернул успешный статус, но нет videoUrl: {status_data}")
                    raise RuntimeError("Veo вернул успешный статус, но нет URL видео")
                
                logger.info(f"Генерация видео завершена успешно: {video_url}")
                return video_url
            
            if status == "failed" or status == "error":
                error_msg = data.get("error") or data.get("errorMessage") or data.get("message") or "Неизвестная ошибка"
                logger.error(f"Veo вернул ошибку: {error_msg}")
                raise RuntimeError(f"Ошибка генерации видео через Veo: {error_msg}")
            
            if status in {"canceled", "cancelled"}:
                logger.error(f"Генерация видео отменена: {status_data}")
                raise RuntimeError("Генерация видео была отменена")
            
            # Если successFlag == 0, продолжаем ждать (это нормально)
            if success_flag == 0:
                logger.debug(f"Генерация в процессе (successFlag=0), продолжаем ожидание...")
        
        # Таймаут
        logger.warning(f"Таймаут генерации видео для task_id: {task_id}")
        raise VeoTimeoutError(task_id)

    async def extend_video(
        self,
        original_task_id: str,
        prompt: str,
        seeds: Optional[int] = None,
        watermark: Optional[str] = None,
    ) -> str:
        """
        Расширяет существующее видео Veo 3.1 на основе оригинального видео и текстового промпта.
        
        Args:
            original_task_id: Task ID оригинального видео (должен быть валидным taskId из генерации)
            prompt: Текст промпта, описывающий как расширить видео
            seeds: Случайное зерно (10000-99999) для воспроизводимости
            watermark: Текст водяного знака (опционально)
            
        Returns:
            taskId для отслеживания статуса расширенного видео
            
        Raises:
            RuntimeError: При ошибке создания задачи расширения
            ValueError: При невалидных параметрах
        """
        payload = {
            "taskId": original_task_id,
            "prompt": prompt,
        }
        
        if seeds:
            if not (10000 <= seeds <= 99999):
                raise ValueError("seeds должен быть в диапазоне 10000-99999")
            payload["seeds"] = seeds
        
        if watermark:
            payload["watermark"] = watermark

        logger.info(f"Запуск расширения видео Veo 3.1 через Kie.ai")
        logger.info(f"Оригинальный taskId: {original_task_id}")
        logger.info(f"Промпт расширения: {prompt}")
        logger.info(f"Параметры: {payload}")

        try:
            logger.info("Отправка запроса на создание задачи расширения видео...")
            create_response = await self._client.post(self.EXTEND_URL, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание расширения: {create_data}")
            
            code = create_data.get("code")
            if code != 200:
                msg = create_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Kie.ai вернул ошибку при расширении: code={code}, msg={msg}")
                raise RuntimeError(f"Ошибка создания задачи расширения Veo 3.1: {msg}")
            
            data = create_data.get("data", {})
            task_id = data.get("taskId")
            if not task_id:
                logger.error(f"Kie.ai не вернул taskId для расширения: {create_data}")
                raise RuntimeError("Kie.ai не вернул ID задачи расширения")
            
            logger.info(f"Task ID расширения: {task_id}")
            return task_id
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка Kie.ai при расширении {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                msg = error_data.get("msg", error_text)
            except Exception:
                msg = error_text
            raise RuntimeError(f"Ошибка Kie.ai при расширении: {msg}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к Kie.ai при расширении: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Kie.ai: {exc}") from exc
        except Exception as exc:
            logger.exception("Неожиданная ошибка Kie.ai при расширении: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Kie.ai при расширении: {exc}") from exc

