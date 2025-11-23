"""Тестовый скрипт для проверки Kie.ai API с grok-imagine"""
import asyncio
import os
import sys
from pathlib import Path

# Добавляем путь к app
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
from loguru import logger

# Загружаем .env
load_dotenv(Path(__file__).parent / ".env")

async def test_kie():
    """Тестирует Kie.ai API"""
    api_key = os.getenv("KIE_API_KEY")
    if not api_key:
        logger.error("KIE_API_KEY не найден в .env")
        return
    
    logger.info(f"API ключ найден: {api_key[:10]}...")
    
    # Импортируем сервис
    from app.services.grok_service_kie import GrokServiceKie
    
    test_prompt = "a beautiful sunset over the ocean"
    test_aspect_ratio = "3:2"
    
    logger.info(f"Тестирование Kie.ai API")
    logger.info(f"Промпт: {test_prompt}")
    logger.info(f"Соотношение сторон: {test_aspect_ratio}")
    
    try:
        service = GrokServiceKie(api_key=api_key)
        logger.info("Сервис создан успешно")
        
        logger.info("Запуск генерации изображения...")
        image_url = await service.generate_image(
            prompt=test_prompt,
            aspect_ratio=test_aspect_ratio
        )
        
        logger.info(f"✅ Успех! URL изображения: {image_url}")
        
    except Exception as e:
        logger.exception(f"❌ Ошибка: {e}")
    finally:
        try:
            await service.close()
        except:
            pass

if __name__ == "__main__":
    logger.add("test_kie.log", rotation="10 MB")
    asyncio.run(test_kie())

