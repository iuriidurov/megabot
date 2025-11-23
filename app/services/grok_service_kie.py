"""Сервис для работы с Grok Image через Kie.ai API"""
from __future__ import annotations

import asyncio
import json
from typing import Optional, Tuple

import httpx
from loguru import logger

from ..config import settings


class GrokTimeoutError(TimeoutError):
    """Исключение для таймаута генерации Grok Image"""
    def __init__(self, task_id: str) -> None:
        super().__init__("Grok Imagine generation timed out")
        self.task_id = task_id
        self.prediction_id = task_id  # Для совместимости


class GrokServiceKie:
    """Сервис для генерации изображений через Kie.ai API (Grok Imagine)"""
    CREATE_URL = "https://api.kie.ai/api/v1/jobs/createTask"
    STATUS_URL = "https://api.kie.ai/api/v1/jobs/recordInfo"
    MODEL_NAME = "grok-imagine/text-to-image"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.kie_api_key
        if not self._api_key:
            raise RuntimeError("Kie.ai API key (KIE_API_KEY) не задан.")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=120, headers=headers)
        logger.info("GrokServiceKie инициализирован с Kie.ai API")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: str = "3:2",
    ) -> str:
        """
        Генерирует изображение через Kie.ai API используя grok-imagine.
        
        Args:
            prompt: Текст промпта для генерации
            aspect_ratio: Соотношение сторон (поддерживается: "2:3", "3:2", "1:1")
            
        Returns:
            URL сгенерированного изображения
            
        Raises:
            RuntimeError: При ошибке генерации
            GrokTimeoutError: При таймауте генерации
        """
        aspect_ratio_normalized = self._normalize_ratio(aspect_ratio)
        
        payload = {
            "model": self.MODEL_NAME,
            "input": {
                "prompt": prompt,
                "aspect_ratio": aspect_ratio_normalized,
            },
        }

        logger.info(f"Запуск генерации Grok Image через Kie.ai")
        logger.info(f"Модель: {self.MODEL_NAME}")
        logger.info(f"Промпт: {prompt}")
        logger.info(f"Параметры: {payload}")

        try:
            logger.info("Отправка запроса на создание задачи...")
            create_response = await self._client.post(self.CREATE_URL, json=payload)
            logger.info(f"Ответ от createTask: статус {create_response.status_code}")
            logger.debug(f"Тело ответа: {create_response.text}")
            
            create_response.raise_for_status()
            create_data = create_response.json()
            logger.info(f"Данные ответа: {create_data}")
            
            if create_data.get("code") != 200:
                error_msg = create_data.get("msg", "Unknown error")
                logger.error(f"Kie.ai createTask вернул код {create_data.get('code')}: {error_msg}")
                raise RuntimeError(f"Kie.ai createTask error: {error_msg}")

            task_id = create_data.get("data", {}).get("taskId")
            if not task_id:
                logger.error(f"Kie.ai не вернул taskId. Полный ответ: {create_data}")
                raise RuntimeError("Kie.ai не вернул taskId для grok-imagine.")

            logger.info(f"Task создан: {task_id}")
            logger.info(f"Начинаю опрос статуса...")

            # Увеличиваем количество попыток и время ожидания
            max_attempts = 90  # 90 попыток * 2 секунды = 3 минуты
            for attempt in range(max_attempts):
                try:
                    status, record = await self.fetch_status(task_id)
                    logger.debug(f"Попытка {attempt + 1}/{max_attempts}, статус: {status}")
                    
                    if status == "success":
                        result_json = record.get("resultJson")
                        if not result_json:
                            logger.error(f"Kie.ai вернул пустой resultJson. Record: {record}")
                            raise RuntimeError("Kie.ai вернул пустой результат для grok-imagine.")
                        
                        try:
                            result = json.loads(result_json)
                        except json.JSONDecodeError as e:
                            logger.error(f"Ошибка парсинга resultJson: {e}, содержимое: {result_json}")
                            raise RuntimeError(f"Не удалось разобрать результат от Kie.ai: {e}")
                        
                        result_urls = result.get("resultUrls") or []
                        if not result_urls:
                            logger.error(f"Kie.ai не вернул resultUrls. Result: {result}")
                            raise RuntimeError("Kie.ai не вернул ссылки на изображение.")
                        
                        image_url = result_urls[0]
                        logger.info(f"Grok Image успешно сгенерирован: {image_url}")
                        return image_url

                    elif status == "fail":
                        fail_msg = record.get("failMsg") or "Grok Imagine reported failure"
                        logger.error(f"Kie.ai вернул статус fail: {fail_msg}")
                        logger.error(f"Промпт, вызвавший ошибку: {prompt}")
                        logger.error(f"Полная информация о задаче: {record}")
                        
                        # Формируем понятное сообщение для пользователя
                        user_friendly_msg = fail_msg
                        if "internal error" in fail_msg.lower():
                            user_friendly_msg = (
                                "Kie.ai вернул внутреннюю ошибку. "
                                "Возможные причины:\n"
                                "• Промпт нарушает политику контента\n"
                                "• Временные проблемы на стороне сервиса\n"
                                "• Попробуйте изменить промпт или использовать другой API (Replicate)"
                            )
                        
                        # Не продолжаем попытки при fail - сразу выбрасываем исключение
                        raise RuntimeError(user_friendly_msg)
                    
                    # Логируем каждые 10 попыток (20 секунд)
                    if (attempt + 1) % 10 == 0:
                        logger.info(f"Ожидание завершения генерации... попытка {attempt + 1}/{max_attempts}, статус: {status}")

                    await asyncio.sleep(2)
                    
                except RuntimeError as runtime_exc:
                    # RuntimeError означает критическую ошибку (fail статус или другая ошибка)
                    # Не продолжаем попытки - пробрасываем исключение дальше
                    if "Kie.ai вернул ошибку" in str(runtime_exc) or "Kie.ai вернул статус fail" in str(runtime_exc):
                        logger.error(f"Критическая ошибка от Kie.ai (попытка {attempt + 1}): {runtime_exc}")
                        raise
                    # Другие RuntimeError - тоже пробрасываем
                    raise
                except Exception as fetch_exc:
                    # Другие ошибки (сеть, таймауты) - логируем и продолжаем
                    logger.warning(f"Ошибка при проверке статуса (попытка {attempt + 1}): {fetch_exc}")
                    await asyncio.sleep(2)
                    continue

            # Если достигли максимального количества попыток
            logger.warning(f"Достигнут таймаут после {max_attempts} попыток")
            raise GrokTimeoutError(task_id)

        except GrokTimeoutError:
            raise
        except httpx.HTTPStatusError as exc:
            logger.exception("HTTP ошибка при запросе к Kie.ai: {}", exc)
            logger.error(f"Статус код: {exc.response.status_code}")
            logger.error(f"Тело ответа: {exc.response.text}")
            raise RuntimeError(f"HTTP ошибка при запросе к Kie.ai: {exc.response.status_code} - {exc.response.text}") from exc
        except Exception as exc:
            logger.exception("Ошибка при генерации Grok Image через Kie.ai: {}", exc)
            raise RuntimeError(f"Ошибка генерации Grok Image: {str(exc)}") from exc

    @staticmethod
    def _normalize_ratio(aspect_ratio: str) -> str:
        """
        Нормализует соотношение сторон для Kie.ai API.
        
        Args:
            aspect_ratio: Соотношение сторон в формате "W:H"
            
        Returns:
            Нормализованное соотношение сторон
        """
        allowed = {"2:3", "3:2", "1:1"}
        ratio = aspect_ratio.replace(" ", "").strip()
        return ratio if ratio in allowed else "3:2"

    async def generate_text_to_video(
        self,
        prompt: str,
        aspect_ratio: str = "2:3",
        mode: str = "normal",
    ) -> str:
        """
        Генерирует видео из текста через Grok Imagine.
        
        Args:
            prompt: Текст промпта для генерации видео
            aspect_ratio: Соотношение сторон (2:3, 3:2, 1:1)
            mode: Режим генерации (fun, normal, spicy)
            
        Returns:
            taskId для отслеживания статуса генерации
        """
        aspect_ratio_normalized = self._normalize_ratio(aspect_ratio)
        
        payload = {
            "model": "grok-imagine/text-to-video",
            "input": {
                "prompt": prompt,
                "aspect_ratio": aspect_ratio_normalized,
                "mode": mode,
            },
        }
        
        logger.info(f"Запуск генерации Grok Text-to-Video через Kie.ai")
        logger.info(f"Промпт: {prompt}")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def generate_image_to_video(
        self,
        prompt: str,
        image_urls: list[str] | None = None,
        task_id: str | None = None,
        index: int = 0,
        mode: str = "normal",
    ) -> str:
        """
        Генерирует видео из изображения через Grok Imagine.
        
        Args:
            prompt: Текст промпта для генерации видео
            image_urls: Список URL изображений (максимум 1)
            task_id: Task ID изображения, сгенерированного Grok (вместо image_urls)
            index: Индекс изображения из task_id (0-5)
            mode: Режим генерации (fun, normal, spicy)
            
        Returns:
            taskId для отслеживания статуса генерации
        """
        input_data: dict = {
            "prompt": prompt,
            "mode": mode,
        }
        
        if task_id:
            input_data["task_id"] = task_id
            input_data["index"] = index
        elif image_urls:
            input_data["image_urls"] = image_urls[:1]  # Только одно изображение
        
        payload = {
            "model": "grok-imagine/image-to-video",
            "input": input_data,
        }
        
        logger.info(f"Запуск генерации Grok Image-to-Video через Kie.ai")
        logger.info(f"Промпт: {prompt}")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def upscale_image(self, task_id: str) -> str:
        """
        Увеличивает разрешение изображения через Grok Upscale.
        
        Args:
            task_id: Task ID изображения, сгенерированного Grok на Kie.ai
            
        Returns:
            taskId для отслеживания статуса апскейла
        """
        payload = {
            "model": "grok-imagine/upscale",
            "input": {
                "task_id": task_id,
            },
        }
        
        logger.info(f"Запуск апскейла Grok через Kie.ai")
        logger.info(f"Task ID изображения: {task_id}")
        logger.info(f"Параметры: {payload}")
        
        return await self._create_task(payload)

    async def _create_task(self, payload: dict) -> str:
        """Создает задачу генерации через Kie.ai API"""
        try:
            logger.info("Отправка запроса на создание задачи...")
            create_response = await self._client.post(self.CREATE_URL, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание: {create_data}")
            
            code = create_data.get("code")
            if code != 200:
                msg = create_data.get("msg", "Неизвестная ошибка")
                logger.error(f"Kie.ai вернул ошибку: code={code}, msg={msg}")
                raise RuntimeError(f"Ошибка создания задачи Grok: {msg}")
            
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

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 180,
        check_interval: int = 10,
    ) -> str:
        """
        Ожидает завершения генерации (видео или изображения).
        
        Args:
            task_id: ID задачи
            max_attempts: Максимальное количество попыток проверки
            check_interval: Интервал между проверками в секундах
            
        Returns:
            URL готового видео или изображения
            
        Raises:
            GrokTimeoutError: При таймауте генерации
            RuntimeError: При ошибке генерации
        """
        logger.info(f"Ожидание завершения генерации, task_id: {task_id}")
        
        for attempt in range(max_attempts):
            await asyncio.sleep(check_interval)
            
            logger.info(f"Проверка статуса, попытка {attempt + 1}/{max_attempts}...")
            status, record = await self.fetch_status(task_id)
            
            logger.debug(f"Статус: {status}, данные: {record}")
            
            if status == "success":
                result_json = record.get("resultJson")
                if not result_json:
                    logger.error(f"Grok вернул успешный статус, но нет resultJson: {record}")
                    raise RuntimeError("Grok вернул успешный статус, но нет результата")
                
                try:
                    result = json.loads(result_json)
                    result_urls = result.get("resultUrls", [])
                    if not result_urls:
                        logger.error(f"Grok вернул успешный статус, но нет resultUrls: {result}")
                        raise RuntimeError("Grok вернул успешный статус, но нет URL")
                    
                    url = result_urls[0] if isinstance(result_urls, list) else result_urls
                    logger.info(f"✅ Генерация завершена успешно: {url}")
                    return url
                except (json.JSONDecodeError, TypeError) as e:
                    logger.error(f"Ошибка парсинга resultJson: {e}, resultJson: {result_json}")
                    raise RuntimeError(f"Ошибка парсинга результата: {e}")
            
            if status == "fail":
                fail_msg = record.get("failMsg", "Неизвестная ошибка")
                logger.error(f"Grok вернул ошибку: {fail_msg}")
                raise RuntimeError(f"Ошибка генерации через Grok: {fail_msg}")
            
            if status in {"running", "waiting", "processing"}:
                logger.debug(f"Генерация в процессе (status={status}), продолжаем ожидание...")
                continue
        
        logger.warning(f"Таймаут генерации для task_id: {task_id}")
        raise GrokTimeoutError(task_id)

    async def fetch_status(self, task_id: str) -> Tuple[str, dict]:
        """
        Получает статус задачи от Kie.ai.
        
        Args:
            task_id: ID задачи Kie.ai
            
        Returns:
            Кортеж (статус, данные записи)
        """
        try:
            logger.debug(f"Запрос статуса для taskId: {task_id}")
            status_response = await self._client.get(
                self.STATUS_URL, params={"taskId": task_id}
            )
            logger.debug(f"Ответ от recordInfo: статус {status_response.status_code}")
            
            status_response.raise_for_status()
            status_data = status_response.json()
            logger.debug(f"Данные статуса: {status_data}")
            
            if status_data.get("code") != 200:
                error_msg = status_data.get("msg", "Unknown error")
                logger.error(f"Kie.ai recordInfo вернул код {status_data.get('code')}: {error_msg}")
                raise RuntimeError(f"Kie.ai recordInfo error: {error_msg}")

            record = status_data.get("data") or {}
            state = record.get("state")
            
            if state == "success":
                return "success", record
            if state == "fail":
                # Возвращаем статус fail, но не выбрасываем исключение
                # Исключение будет выброшено в generate_image
                fail_msg = record.get("failMsg") or "Grok Imagine reported failure"
                logger.error(f"Kie.ai вернул статус fail: {fail_msg}")
                return "fail", record
            
            # "waiting" и "running" - это промежуточные статусы
            # Оба означают, что генерация еще идет
            if state in ("waiting", "running", "processing"):
                return "running", record
            
            # Неизвестный статус - считаем как running
            logger.warning(f"Неизвестный статус от Kie.ai: {state}, считаем как running")
            return "running", record
            
        except httpx.HTTPStatusError as exc:
            logger.error(f"HTTP ошибка при запросе статуса: {exc.response.status_code}")
            logger.error(f"Тело ответа: {exc.response.text}")
            raise RuntimeError(f"HTTP ошибка при запросе статуса: {exc.response.status_code}") from exc
        except Exception as exc:
            logger.exception("Ошибка при получении статуса задачи {}: {}", task_id, exc)
            raise RuntimeError(f"Не удалось получить статус: {str(exc)}") from exc

