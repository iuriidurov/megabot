"""Тестовый скрипт для проверки Replicate API с grok-2-image"""
import asyncio
import os
import sys
from pathlib import Path

# Добавляем путь к app
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
import replicate
from loguru import logger

# Загружаем .env
load_dotenv(Path(__file__).parent / ".env")

async def test_replicate():
    """Тестирует Replicate API"""
    api_key = os.getenv("REPLICATE_API_KEY")
    if not api_key:
        logger.error("REPLICATE_API_KEY не найден в .env")
        return
    
    os.environ["REPLICATE_API_TOKEN"] = api_key
    logger.info(f"API ключ установлен: {api_key[:10]}...")
    
    model_name = "xai/grok-2-image"
    test_prompt = "a beautiful sunset over the ocean"
    
    logger.info(f"Тестирование модели: {model_name}")
    logger.info(f"Промпт: {test_prompt}")
    
    try:
        # Тест 1: Проверка доступности модели
        logger.info("Тест 1: Проверка доступности модели...")
        try:
            model = replicate.models.get("xai/grok-2-image")
            logger.info(f"Модель найдена: {model}")
        except Exception as e:
            logger.error(f"Модель не найдена: {e}")
            return
        
        # Тест 2: Создание prediction
        logger.info("Тест 2: Создание prediction...")
        loop = asyncio.get_event_loop()
        
        try:
            prediction = await loop.run_in_executor(
                None,
                lambda: replicate.predictions.create(
                    model=model_name,
                    input={"prompt": test_prompt}
                )
            )
            logger.info(f"Prediction создан: {prediction.id}")
            logger.info(f"Статус: {prediction.status}")
            logger.info(f"URL: https://replicate.com/predictions/{prediction.id}")
            
            # Ждем завершения
            max_wait = 180  # Увеличиваем до 3 минут
            elapsed = 0
            last_logs = ""
            while elapsed < max_wait:
                await loop.run_in_executor(None, prediction.reload)
                logger.info(f"Статус через {elapsed}с: {prediction.status}")
                
                # Показываем логи, если они изменились
                current_logs = getattr(prediction, "logs", "") or ""
                if current_logs != last_logs:
                    logger.info(f"Логи prediction:\n{current_logs}")
                    last_logs = current_logs
                
                if prediction.status == "succeeded":
                    logger.info(f"✅ Успех! Output: {prediction.output}")
                    logger.info(f"Output тип: {type(prediction.output)}")
                    logger.info(f"Output repr: {repr(prediction.output)}")
                    
                    # Пробуем извлечь URL
                    output = prediction.output
                    if isinstance(output, str):
                        logger.info(f"URL изображения: {output}")
                    elif hasattr(output, 'url'):
                        logger.info(f"URL из FileOutput: {output.url}")
                    else:
                        logger.warning(f"Неожиданный формат output: {type(output)}")
                    break
                elif prediction.status in ("failed", "canceled"):
                    error = getattr(prediction, "error", "Unknown")
                    logger.error(f"❌ Ошибка: {error}")
                    if hasattr(prediction, "logs"):
                        logger.error(f"Логи ошибки:\n{prediction.logs}")
                    break
                
                await asyncio.sleep(2)
                elapsed += 2
            
            if elapsed >= max_wait:
                logger.warning(f"⚠️ Достигнут таймаут {max_wait} секунд")
                logger.info(f"Последний статус: {prediction.status}")
                logger.info(f"Последние логи:\n{getattr(prediction, 'logs', 'Нет логов')}")
                logger.info(f"Prediction URL: https://replicate.com/predictions/{prediction.id}")
            
        except Exception as e:
            logger.error(f"Ошибка при создании prediction: {e}")
            logger.exception("Детали ошибки:")
            
            # Тест 3: Попытка через replicate.run
            logger.info("Тест 3: Попытка через replicate.run...")
            try:
                output = await loop.run_in_executor(
                    None,
                    lambda: replicate.run(
                        model_name,
                        input={"prompt": test_prompt}
                    )
                )
                logger.info(f"replicate.run успешен! Output: {output}")
                logger.info(f"Output тип: {type(output)}")
            except Exception as run_e:
                logger.error(f"Ошибка при replicate.run: {run_e}")
                logger.exception("Детали ошибки:")
        
    except Exception as e:
        logger.exception(f"Общая ошибка: {e}")

if __name__ == "__main__":
    logger.add("test_replicate.log", rotation="10 MB")
    asyncio.run(test_replicate())

