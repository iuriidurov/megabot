"""Сервис для работы с Qwen Image через Kie.ai API"""
from __future__ import annotations

import asyncio
import json
from typing import Optional, Tuple

import httpx
from loguru import logger

from ..config import settings


class QwenImageTimeoutError(TimeoutError):
    """Исключение для таймаута генерации Qwen Image"""
    def __init__(self, task_id: str) -> None:
        super().__init__("Qwen Image generation timed out")
        self.task_id = task_id
        self.prediction_id = task_id  # Для совместимости


class QwenImageService:
    """Сервис для генерации изображений через Kie.ai API (Qwen Image)"""
    CREATE_URL = "https://api.kie.ai/api/v1/jobs/createTask"
    STATUS_URL = "https://api.kie.ai/api/v1/jobs/recordInfo"
    MODEL_NAME_TEXT = "qwen/text-to-image"  # Для text-to-image
    MODEL_NAME_IMAGE = "qwen/image-to-image"  # Для image-to-image (предположительно)

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.kie_api_key
        if not self._api_key:
            raise RuntimeError("Kie.ai API key (KIE_API_KEY) не задан.")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=120, headers=headers)
        logger.info("QwenImageService инициализирован с Kie.ai API")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    @staticmethod
    def _normalize_image_size(aspect_ratio: str) -> str:
        """
        Нормализует соотношение сторон для Qwen Image API.
        
        Args:
            aspect_ratio: Соотношение сторон в формате "W:H" или "1:1"
            
        Returns:
            Нормализованный размер изображения для API
        """
        ratio = aspect_ratio.replace(" ", "").strip().lower()
        
        # Маппинг соотношений сторон на размеры Qwen Image
        size_mapping = {
            "1:1": "square",
            "4:3": "landscape_4_3",
            "3:4": "portrait_4_3",
            "16:9": "landscape_16_9",
            "9:16": "portrait_16_9",
        }
        
        # Пробуем найти точное совпадение
        if ratio in size_mapping:
            return size_mapping[ratio]
        
        # Пробуем найти близкое совпадение
        if "1:1" in ratio or "square" in ratio:
            return "square"
        if "4:3" in ratio or "landscape" in ratio:
            return "landscape_4_3"
        if "3:4" in ratio or "portrait" in ratio:
            return "portrait_4_3"
        if "16:9" in ratio:
            return "landscape_16_9"
        if "9:16" in ratio:
            return "portrait_16_9"
        
        # По умолчанию
        return "square"

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: str = "1:1",
        image_url: Optional[str] = None,  # Для image-to-image
        strength: float = 0.8,  # Для image-to-image
        output_format: str = "png",
        negative_prompt: Optional[str] = None,
        acceleration: str = "regular",
    ) -> str:
        """
        Генерирует изображение через Kie.ai API используя Qwen Image.
        
        Args:
            prompt: Текст промпта для генерации
            aspect_ratio: Соотношение сторон (1:1, 4:3, 3:4, 16:9, 9:16)
            image_url: URL изображения для image-to-image режима
            strength: Сила денойзинга для image-to-image (0.0-1.0)
            output_format: Формат выходного изображения (png, jpeg)
            negative_prompt: Негативный промпт
            acceleration: Уровень ускорения (none, regular, high)
            
        Returns:
            URL сгенерированного изображения
            
        Raises:
            RuntimeError: При ошибке генерации
            QwenImageTimeoutError: При таймауте генерации
        """
        image_size = self._normalize_image_size(aspect_ratio)
        
        # Определяем модель в зависимости от режима
        model_name = self.MODEL_NAME_IMAGE if image_url else self.MODEL_NAME_TEXT
        
        input_params = {
            "prompt": prompt,
            "image_size": image_size,
            "output_format": output_format.lower(),
            "acceleration": acceleration,
        }
        
        if image_url:
            input_params["image_url"] = image_url
            input_params["strength"] = strength
        
        if negative_prompt:
            input_params["negative_prompt"] = negative_prompt
        
        payload = {
            "model": model_name,
            "input": input_params,
        }

        logger.info(f"Запуск генерации Qwen Image через Kie.ai")
        logger.info(f"Модель: {model_name}")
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
                raise RuntimeError("Kie.ai не вернул taskId для qwen-image.")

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
                            raise RuntimeError("Kie.ai вернул пустой результат для qwen-image.")
                        
                        try:
                            result = json.loads(result_json)
                        except json.JSONDecodeError as e:
                            logger.error(f"Ошибка парсинга resultJson: {e}, содержимое: {result_json}")
                            raise RuntimeError(f"Не удалось разобрать результат от Kie.ai: {e}")
                        
                        # Qwen Image возвращает результат в другом формате
                        # Проверяем разные возможные форматы
                        image_url = None
                        if isinstance(result, dict):
                            # Может быть прямая ссылка на изображение
                            if "url" in result:
                                image_url = result["url"]
                            elif "image_url" in result:
                                image_url = result["image_url"]
                            elif "output" in result:
                                output = result["output"]
                                if isinstance(output, str):
                                    image_url = output
                                elif isinstance(output, dict) and "url" in output:
                                    image_url = output["url"]
                            elif "resultUrls" in result:
                                result_urls = result.get("resultUrls") or []
                                if result_urls:
                                    image_url = result_urls[0]
                        elif isinstance(result, str):
                            image_url = result
                        elif isinstance(result, list) and result:
                            # Если список, берем первый элемент
                            first_item = result[0]
                            if isinstance(first_item, str):
                                image_url = first_item
                            elif isinstance(first_item, dict) and "url" in first_item:
                                image_url = first_item["url"]
                        
                        if not image_url:
                            logger.error(f"Qwen Image не вернул URL. Result: {result}")
                            raise RuntimeError("Qwen Image не вернул ссылку на изображение.")
                        
                        logger.info(f"Qwen Image успешно сгенерирован: {image_url}")
                        return image_url

                    elif status == "fail":
                        fail_msg = record.get("failMsg") or "Qwen Image reported failure"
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
                                "• Попробуйте изменить промпт"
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
            raise QwenImageTimeoutError(task_id)

        except QwenImageTimeoutError:
            raise
        except httpx.HTTPStatusError as exc:
            logger.exception("HTTP ошибка при запросе к Kie.ai: {}", exc)
            logger.error(f"Статус код: {exc.response.status_code}")
            logger.error(f"Тело ответа: {exc.response.text}")
            raise RuntimeError(f"HTTP ошибка при запросе к Kie.ai: {exc.response.status_code} - {exc.response.text}") from exc
        except Exception as exc:
            logger.exception("Ошибка при генерации Qwen Image через Kie.ai: {}", exc)
            raise RuntimeError(f"Ошибка генерации Qwen Image: {str(exc)}") from exc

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
                fail_msg = record.get("failMsg") or "Qwen Image reported failure"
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

