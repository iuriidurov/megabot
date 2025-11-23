from __future__ import annotations

import asyncio
import os
from typing import Optional

import replicate
from loguru import logger

from ..config import settings


class GrokTimeoutError(TimeoutError):
    """Исключение для таймаута генерации Grok Image"""
    def __init__(self, prediction_id: str) -> None:
        super().__init__("Grok Image generation timed out")
        self.task_id = prediction_id  # Для совместимости со старым кодом
        self.prediction_id = prediction_id


class GrokService:
    MODEL_NAME = "xai/grok-2-image"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.replicate_api_key
        if not self._api_key:
            raise RuntimeError("Replicate API key (REPLICATE_API_KEY) не задан.")
        
        # Устанавливаем API ключ для Replicate
        os.environ["REPLICATE_API_TOKEN"] = self._api_key
        logger.info("GrokService инициализирован с Replicate API")

    async def close(self) -> None:
        """Закрытие сервиса (Replicate не требует явного закрытия)"""
        pass

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: str = "3:2",
    ) -> str:
        """
        Генерирует изображение через Replicate API используя grok-2-image.
        
        Args:
            prompt: Текст промпта для генерации
            aspect_ratio: Соотношение сторон (поддерживается: "1:1", "3:2", "2:3")
            
        Returns:
            URL сгенерированного изображения
            
        Raises:
            RuntimeError: При ошибке генерации
            GrokTimeoutError: При таймауте (не используется в Replicate, но оставлено для совместимости)
        """
        # Согласно схеме модели, grok-2-image принимает только prompt
        # aspect_ratio не поддерживается этой моделью
        input_params = {
            "prompt": prompt,
        }
        
        # Примечание: grok-2-image не поддерживает aspect_ratio
        # Параметр игнорируется для этой модели
        
        try:
            logger.info(f"Запуск генерации Grok Image через Replicate")
            logger.info(f"Модель: {self.MODEL_NAME}")
            logger.info(f"Промпт: {prompt}")
            logger.info(f"Параметры: {input_params}")
            
            # Создаем prediction асинхронно
            # Используем run_in_executor для синхронных операций Replicate
            loop = asyncio.get_event_loop()
            
            # Создаем prediction
            # Replicate принимает либо model (owner/model), либо version (owner/model:version)
            # Используем model для автоматического выбора последней версии
            try:
                # Пробуем использовать predictions.create с model
                logger.debug("Попытка создать prediction через predictions.create с model")
                prediction = await loop.run_in_executor(
                    None,
                    lambda: replicate.predictions.create(
                        model=self.MODEL_NAME,
                        input=input_params,
                    )
                )
            except Exception as create_exc:
                logger.warning(f"Ошибка при создании prediction через model: {create_exc}")
                logger.warning(f"Попытка использовать альтернативный метод...")
                
                # Пробуем альтернативный способ - через replicate.run
                try:
                    logger.debug("Попытка использовать replicate.run напрямую")
                    output = await loop.run_in_executor(
                        None,
                        lambda: replicate.run(
                            self.MODEL_NAME,
                            input=input_params,
                        )
                    )
                    # Если replicate.run работает, извлекаем URL сразу
                    image_url = self._extract_image_url(output)
                    if image_url:
                        logger.info(f"Grok Image успешно сгенерирован через replicate.run: {image_url}")
                        return image_url
                    else:
                        raise RuntimeError("replicate.run вернул результат, но не удалось извлечь URL")
                except Exception as run_exc:
                    logger.error(f"Ошибка при использовании replicate.run: {run_exc}")
                    logger.error(f"Исходная ошибка create: {create_exc}")
                    raise RuntimeError(f"Не удалось создать prediction в Replicate. Create error: {str(create_exc)}, Run error: {str(run_exc)}") from create_exc
            
            prediction_id = prediction.id
            logger.info(f"Prediction создан: {prediction_id}, статус: {prediction.status}")
            logger.info(f"Prediction объект: {prediction}")
            logger.info(f"Prediction URL: https://replicate.com/predictions/{prediction_id}")
            
            # Ждем завершения с таймаутом (максимум 180 секунд = 3 минуты)
            # Grok-2-image может генерировать долго
            max_wait_time = 180
            check_interval = 2
            elapsed_time = 0
            last_logs = ""
            
            while elapsed_time < max_wait_time:
                # Обновляем статус prediction
                await loop.run_in_executor(None, prediction.reload)
                
                # Показываем логи, если они изменились
                current_logs = getattr(prediction, "logs", "") or ""
                if current_logs != last_logs and current_logs:
                    logger.info(f"Логи prediction {prediction_id}:\n{current_logs}")
                    last_logs = current_logs
                
                # Логируем каждые 10 секунд для отслеживания прогресса
                if elapsed_time % 10 == 0:
                    logger.info(f"Prediction {prediction_id} статус: {prediction.status}, время ожидания: {elapsed_time}с")
                
                if prediction.status == "succeeded":
                    output = prediction.output
                    logger.info(f"Prediction завершен успешно. Output тип: {type(output)}")
                    logger.info(f"Output значение: {output}")
                    logger.info(f"Output repr: {repr(output)}")
                    
                    image_url = self._extract_image_url(output)
                    logger.info(f"Извлеченный URL: {image_url}")
                    
                    if image_url:
                        logger.info(f"Grok Image успешно сгенерирован: {image_url}")
                        return image_url
                    else:
                        logger.error(f"Не удалось извлечь URL из output: {output}")
                        logger.error(f"Тип output: {type(output)}")
                        if hasattr(output, '__dict__'):
                            logger.error(f"Атрибуты output: {dir(output)}")
                        raise RuntimeError(f"Replicate вернул успешный статус, но не удалось извлечь URL изображения. Output: {output}, тип: {type(output)}")
                
                elif prediction.status in ("failed", "canceled"):
                    error_msg = getattr(prediction, "error", "Unknown error")
                    logs = getattr(prediction, "logs", None)
                    logger.error(f"Prediction {prediction_id} завершился со статусом {prediction.status}")
                    logger.error(f"Ошибка: {error_msg}")
                    if logs:
                        logger.error(f"Логи prediction: {logs}")
                        # Проверяем на проблему с модерацией OpenAI
                        if "Moderation check failed" in logs or "account_deactivated" in logs:
                            raise RuntimeError(
                                "⚠️ Проблема с модерацией контента на Replicate. "
                                "Модель grok-2-image использует OpenAI для модерации, но аккаунт OpenAI на Replicate деактивирован. "
                                "Попробуйте использовать другую модель (например, Nana Banana через Fal.ai) или повторите попытку позже."
                            )
                    raise RuntimeError(f"Генерация изображения завершилась со статусом {prediction.status}: {error_msg}")
                
                # Ждем перед следующей проверкой
                await asyncio.sleep(check_interval)
                elapsed_time += check_interval
            
            # Если достигли таймаута, проверяем логи на проблему с модерацией
            final_logs = getattr(prediction, "logs", "") or ""
            if "Moderation check failed" in final_logs or "account_deactivated" in final_logs:
                logger.error(f"Обнаружена проблема с модерацией OpenAI в логах prediction {prediction_id}")
                raise RuntimeError(
                    "⚠️ Проблема с модерацией контента на Replicate. "
                    "Модель grok-2-image использует OpenAI для модерации, но аккаунт OpenAI на Replicate деактивирован. "
                    "Генерация не может завершиться. Попробуйте использовать другую модель (например, Nana Banana через Fal.ai) или повторите попытку позже."
                )
            
            # Если достигли таймаута, выбрасываем исключение с prediction_id для возможности проверки статуса
            logger.warning(f"Prediction {prediction_id} не завершился за {max_wait_time} секунд")
            logger.warning(f"Последние логи: {final_logs[:500]}...")  # Первые 500 символов логов
            raise GrokTimeoutError(prediction_id)
            
        except GrokTimeoutError:
            raise
        except Exception as exc:
            logger.exception("Ошибка при генерации Grok Image через Replicate: {}", exc)
            raise RuntimeError(f"Ошибка генерации Grok Image: {str(exc)}") from exc
    
    @staticmethod
    def _extract_image_url(output) -> Optional[str]:
        """
        Извлекает URL изображения из ответа Replicate.
        
        Args:
            output: Результат от Replicate (может быть списком, строкой или FileOutput)
            
        Returns:
            URL изображения или None если не удалось извлечь
        """
        if isinstance(output, list) and len(output) > 0:
            first_item = output[0]
            # Проверяем, является ли это FileOutput объектом
            if hasattr(first_item, 'url'):
                return first_item.url
            elif isinstance(first_item, str):
                return first_item
            else:
                # Пытаемся преобразовать в строку
                return str(first_item)
        elif isinstance(output, str):
            return output
        elif hasattr(output, 'url'):
            # Если output сам является FileOutput объектом
            return output.url
        elif output:
            # Последняя попытка - преобразовать в строку
            return str(output)
        return None

    @staticmethod
    def _normalize_ratio(aspect_ratio: str) -> str:
        """
        Нормализует соотношение сторон для Replicate API.
        
        Args:
            aspect_ratio: Соотношение сторон в формате "W:H"
            
        Returns:
            Нормализованное соотношение сторон или None если не поддерживается
        """
        # Replicate может поддерживать разные форматы, проверяем документацию
        # Для grok-2-image обычно поддерживаются стандартные соотношения
        allowed = {"1:1", "3:2", "2:3", "16:9", "9:16", "4:3", "3:4"}
        ratio = aspect_ratio.replace(" ", "").strip()
        return ratio if ratio in allowed else "3:2"

    async def fetch_status(self, prediction_id: str) -> tuple[str, dict]:
        """
        Получает статус предсказания Replicate (для совместимости со старым кодом).
        
        Args:
            prediction_id: ID предсказания Replicate
            
        Returns:
            Кортеж (статус, данные)
        """
        try:
            loop = asyncio.get_event_loop()
            
            # Получаем prediction асинхронно
            prediction = await loop.run_in_executor(
                None,
                lambda: replicate.predictions.get(prediction_id)
            )
            
            # Обновляем статус
            await loop.run_in_executor(None, prediction.reload)
            
            status = prediction.status
            
            if status == "succeeded":
                return "success", {
                    "output": prediction.output,
                    "input": getattr(prediction, "input", {})
                }
            elif status in ("failed", "canceled"):
                error_msg = getattr(prediction, "error", "Unknown error")
                raise RuntimeError(f"Grok Image генерация завершилась со статусом: {status}, ошибка: {error_msg}")
            else:
                return "running", {
                    "status": status,
                    "input": getattr(prediction, "input", {})
                }
        except Exception as exc:
            logger.exception("Ошибка при получении статуса предсказания: {}", exc)
            raise RuntimeError(f"Не удалось получить статус: {str(exc)}") from exc


