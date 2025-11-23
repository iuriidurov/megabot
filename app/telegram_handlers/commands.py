from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

from .keyboards import get_main_menu


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_chat:
        await context.bot.send_message(
            chat_id=update.effective_chat.id,
            text=(
                "Привет! Я МегаБот-помощник Юрия Дурова. Я могу отвечать на вопросы, находить в интернете любую "
                "информацию, обрабатывать голосовые сообщения, создавать изображения, видео и аудио и многое другое. "
                "Просто выбери нужный раздел в меню ниже или напиши запрос."
            ),
            reply_markup=get_main_menu(),
        )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_chat:
        await context.bot.send_message(
            chat_id=update.effective_chat.id,
            text=(
                "• Используй кнопки меню для быстрого доступа к функциям.\n"
                "• Отправь текстовый запрос — я постараюсь ответить.\n"
                "• Присылай голосовые сообщения — я их расшифрую.\n"
                "• Если хочешь картинку, напиши, что должен сгенерировать, укажи стиль, формат и "
                "соотношение сторон (например: 16:9).\n"
                "• По умолчанию делаю изображения в PNG и соотношении 1:1."
            ),
        )

