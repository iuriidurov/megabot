"""Тестовый скрипт для проверки Qwen Image API через Kie.ai"""
import asyncio
import os
import sys
from pathlib import Path

# Добавляем путь к app
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
from loguru import logger
import httpx

# Загружаем .env
load_dotenv(Path(__file__).parent / ".env")

async def test_qwen():
    """Тестирует Qwen Image API через Kie.ai"""
    api_key = os.getenv("KIE_API_KEY")
    if not api_key:
        logger.error("KIE_API_KEY не найден в .env")
        return
    
    logger.info(f"API ключ найден: {api_key[:10]}...")
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    # Пробуем разные варианты названий моделей
    model_names = [
        "qwen/text-to-image",
        "qwen/image-to-image",
        "qwen-image",
        "qwen-image/text-to-image",
        "qwen-image/image-to-image",
        "qwen-image-v1",
    ]
    
    test_prompt = "a beautiful sunset over the ocean"
    
    async with httpx.AsyncClient(timeout=30, headers=headers) as client:
        for model_name in model_names:
            logger.info(f"\n{'='*50}")
            logger.info(f"Тестирование модели: {model_name}")
            
            payload = {
                "model": model_name,
                "input": {
                    "prompt": test_prompt,
                    "image_size": "square",
                    "output_format": "png",
                    "acceleration": "regular",
                },
            }
            
            try:
                logger.info(f"Отправка запроса...")
                response = await client.post(
                    "https://api.kie.ai/api/v1/jobs/createTask",
                    json=payload
                )
                
                logger.info(f"Статус: {response.status_code}")
                logger.info(f"Ответ: {response.text}")
                
                if response.status_code == 200:
                    data = response.json()
                    if data.get("code") == 200:
                        task_id = data.get("data", {}).get("taskId")
                        logger.info(f"✅ Успех! Модель работает: {model_name}")
                        logger.info(f"Task ID: {task_id}")
                        return model_name
                    else:
                        logger.warning(f"Код ответа: {data.get('code')}, сообщение: {data.get('msg')}")
                else:
                    logger.warning(f"HTTP ошибка: {response.status_code}")
                    
            except Exception as e:
                logger.error(f"Ошибка при тестировании {model_name}: {e}")
    
    logger.error("❌ Ни одна из моделей не сработала")
    logger.info("\nПопробуйте проверить документацию Kie.ai для правильного названия модели Qwen Image")

if __name__ == "__main__":
    logger.add("test_qwen.log", rotation="10 MB")
    asyncio.run(test_qwen())

