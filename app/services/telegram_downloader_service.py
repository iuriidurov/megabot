"""Сервис для скачивания медиа из Telegram сообщений"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Optional, Dict

from loguru import logger


class TelegramDownloaderService:
    """Сервис для скачивания медиа из Telegram сообщений по ссылке"""
    
    # Паттерны для определения типа ссылки Telegram
    # Формат: https://t.me/username/123 или https://t.me/c/chat_id/message_id
    TELEGRAM_MESSAGE_PATTERN = re.compile(
        r't\.me/(?:c/(\d+)|([^/]+))/(\d+)',
        re.IGNORECASE
    )
    
    def __init__(self) -> None:
        """Инициализация сервиса"""
        logger.info("TelegramDownloaderService инициализирован")
    
    def is_telegram_url(self, url: str) -> bool:
        """
        Проверяет, является ли URL ссылкой на Telegram сообщение
        
        Args:
            url: URL для проверки
            
        Returns:
            True, если это Telegram URL
        """
        if not url or not isinstance(url, str):
            return False
        
        return 't.me/' in url.lower() and bool(self.TELEGRAM_MESSAGE_PATTERN.search(url.lower()))
    
    def parse_telegram_link(self, url: str) -> Optional[Dict[str, str]]:
        """
        Парсит ссылку на Telegram сообщение
        
        Args:
            url: Telegram URL
            
        Returns:
            Словарь с chat_id и message_id или None
        """
        match = self.TELEGRAM_MESSAGE_PATTERN.search(url.lower())
        if not match:
            return None
        
        chat_id_or_username = match.group(1) or match.group(2)
        message_id = match.group(3)
        
        return {
            'chat_identifier': chat_id_or_username,  # Может быть username или chat_id
            'message_id': message_id,
            'is_private_chat': bool(match.group(1))  # Если есть c/, то это приватный чат
        }
    
    async def download_media_from_message(
        self,
        bot,
        chat_identifier: str,
        message_id: int,
        is_private_chat: bool = False
    ) -> Dict[str, any]:
        """
        Скачивает медиа из Telegram сообщения
        
        Args:
            bot: Экземпляр Telegram Bot
            chat_identifier: Username канала/группы или chat_id (для приватных)
            message_id: ID сообщения
            is_private_chat: True, если это приватный чат (формат c/chat_id)
            
        Returns:
            Словарь с информацией о скачанном контенте:
            {
                'success': bool,
                'media_paths': List[str],  # Пути к скачанным файлам
                'caption': str,  # Подпись к сообщению
                'media_type': str,  # 'video', 'photo', 'document', 'audio', 'voice'
                'error': Optional[str]
            }
        """
        try:
            # Пытаемся получить сообщение через forwardMessage
            # Это работает только если бот является участником чата/канала
            try:
                if is_private_chat:
                    # Для приватных чатов используем chat_id (должен начинаться с -)
                    chat_id = f"-{chat_identifier}" if not chat_identifier.startswith("-") else chat_identifier
                    from_chat_id = int(chat_id)
                else:
                    # Для публичных каналов/групп используем username
                    from_chat_id = f"@{chat_identifier}" if not chat_identifier.startswith("@") else chat_identifier
                
                # Пересылаем сообщение самому себе (боту)
                # Это позволяет получить доступ к медиафайлам
                message = await bot.forward_message(
                    chat_id=bot.id,  # Пересылаем самому себе
                    from_chat_id=from_chat_id,
                    message_id=int(message_id)
                )
            except Exception as e:
                logger.error(f"Не удалось получить сообщение: {e}")
                error_msg = str(e)
                if "chat not found" in error_msg.lower() or "not found" in error_msg.lower():
                    return {
                        'success': False,
                        'error': 'Чат/канал не найден. Убедитесь, что бот добавлен в канал/группу.'
                    }
                elif "message not found" in error_msg.lower():
                    return {
                        'success': False,
                        'error': 'Сообщение не найдено. Проверьте правильность ссылки.'
                    }
                else:
                    return {
                        'success': False,
                        'error': f'Не удалось получить сообщение. Возможные причины:\n• Бот не добавлен в канал/группу\n• Сообщение не существует\n• Недостаточно прав\n\nОшибка: {error_msg}'
                    }
            
            # Проверяем, есть ли медиа в сообщении
            media_paths = []
            media_type = None
            caption = message.caption or ""
            
            # Создаем временную директорию для скачивания
            temp_dir = tempfile.TemporaryDirectory()
            temp_path = Path(temp_dir.name)
            
            # Проверяем тип медиа
            if message.video:
                media_type = "video"
                video_file = await bot.get_file(message.video.file_id)
                file_path = temp_path / f"video_{message_id}.mp4"
                await video_file.download_to_drive(custom_path=str(file_path))
                media_paths.append(str(file_path))
                
            elif message.photo:
                media_type = "photo"
                # Берем фото наибольшего размера
                photo = message.photo[-1]
                photo_file = await bot.get_file(photo.file_id)
                file_path = temp_path / f"photo_{message_id}.jpg"
                await photo_file.download_to_drive(custom_path=str(file_path))
                media_paths.append(str(file_path))
                
            elif message.document:
                media_type = "document"
                doc_file = await bot.get_file(message.document.file_id)
                file_extension = Path(message.document.file_name or "file").suffix or ".bin"
                file_path = temp_path / f"document_{message_id}{file_extension}"
                await doc_file.download_to_drive(custom_path=str(file_path))
                media_paths.append(str(file_path))
                
            elif message.audio:
                media_type = "audio"
                audio_file = await bot.get_file(message.audio.file_id)
                file_extension = Path(message.audio.file_name or "audio").suffix or ".mp3"
                file_path = temp_path / f"audio_{message_id}{file_extension}"
                await audio_file.download_to_drive(custom_path=str(file_path))
                media_paths.append(str(file_path))
                
            elif message.voice:
                media_type = "voice"
                voice_file = await bot.get_file(message.voice.file_id)
                file_path = temp_path / f"voice_{message_id}.ogg"
                await voice_file.download_to_drive(custom_path=str(file_path))
                media_paths.append(str(file_path))
                
            elif message.video_note:
                media_type = "video_note"
                video_note_file = await bot.get_file(message.video_note.file_id)
                file_path = temp_path / f"video_note_{message_id}.mp4"
                await video_note_file.download_to_drive(custom_path=str(file_path))
                media_paths.append(str(file_path))
                
            else:
                return {
                    'success': False,
                    'error': 'В сообщении нет медиафайлов (видео, фото, документов, аудио)'
                }
            
            # Добавляем временную директорию в результат, чтобы ее можно было удалить после использования
            result = {
                'success': True,
                'media_type': media_type,
                'media_paths': media_paths,
                'caption': caption,
                'temp_dir': temp_dir  # Важно: сохраняем ссылку на временную директорию
            }
            
            return result
            
        except Exception as e:
            logger.exception("Ошибка при скачивании медиа из Telegram: {}", e)
            return {
                'success': False,
                'error': f'Ошибка скачивания: {str(e)}'
            }
    
    async def close(self) -> None:
        """Закрытие сервиса (если требуется)"""
        pass

