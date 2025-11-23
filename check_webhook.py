"""Скрипт для проверки и удаления webhook"""
import asyncio
from telegram import Bot
from app.config import settings

async def check_and_delete_webhook():
    bot = Bot(token=settings.telegram_token)
    
    # Проверяем текущий webhook
    webhook_info = await bot.get_webhook_info()
    print(f"Текущий webhook: {webhook_info.url}")
    print(f"Pending updates: {webhook_info.pending_update_count}")
    print(f"Last error: {webhook_info.last_error_message}")
    
    if webhook_info.url:
        print(f"\nWARNING: У бота настроен webhook: {webhook_info.url}")
        print("Удаляем webhook...")
        await bot.delete_webhook(drop_pending_updates=True)
        print("OK: Webhook удален!")
    else:
        print("\nOK: Webhook не настроен, polling должен работать")

if __name__ == "__main__":
    asyncio.run(check_and_delete_webhook())

