"""Сервис для скачивания контента из Instagram"""
from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from typing import Optional, Dict, List, Tuple

from loguru import logger

try:
    from parth_dl import InstagramDownloader
except ImportError:
    InstagramDownloader = None
    logger.warning("parth-dl не установлен. Instagram downloader будет недоступен.")


class InstagramDownloaderService:
    """Сервис для скачивания медиа из Instagram постов, Reels и профилей"""
    
    # Паттерны для определения типа контента
    POST_PATTERN = re.compile(r'instagram\.com/p/([^/?]+)')
    REEL_PATTERN = re.compile(r'instagram\.com/reel/([^/?]+)')
    IGTV_PATTERN = re.compile(r'instagram\.com/tv/([^/?]+)')
    PROFILE_PATTERN = re.compile(r'instagram\.com/([^/?]+)/?$')
    
    def __init__(self) -> None:
        """Инициализация сервиса"""
        if InstagramDownloader is None:
            raise RuntimeError("parth-dl не установлен. Установите: pip install parth-dl")
        
        self.downloader = InstagramDownloader(verbose=False)
        logger.info("InstagramDownloaderService инициализирован")
    
    def is_instagram_url(self, url: str) -> bool:
        """
        Проверяет, является ли URL ссылкой на Instagram
        
        Args:
            url: URL для проверки
            
        Returns:
            True, если это Instagram URL
        """
        if not url or not isinstance(url, str):
            return False
        
        return 'instagram.com' in url.lower()
    
    def get_content_type(self, url: str) -> str:
        """
        Определяет тип контента по URL
        
        Args:
            url: Instagram URL
            
        Returns:
            Тип контента: 'post', 'reel', 'igtv', 'profile' или 'unknown'
        """
        url_lower = url.lower()
        
        if self.REEL_PATTERN.search(url_lower):
            return 'reel'
        elif self.IGTV_PATTERN.search(url_lower):
            return 'igtv'
        elif self.POST_PATTERN.search(url_lower):
            return 'post'
        elif self.PROFILE_PATTERN.search(url_lower):
            return 'profile'
        else:
            return 'unknown'
    
    async def download_media(self, url: str) -> Dict[str, any]:
        """
        Скачивает медиа из Instagram поста/Reels/профиля
        
        Args:
            url: Instagram URL
            
            Returns:
            Словарь с информацией о скачанном контенте:
            {
                'type': 'post' | 'reel' | 'igtv' | 'profile',
                'media_paths': List[str],  # Пути к скачанным файлам
                'caption': str,  # Подпись к посту
                'username': str,  # Имя пользователя
                'success': bool,
                'error': Optional[str]
            }
        """
        if not self.is_instagram_url(url):
            return {
                'success': False,
                'error': 'Неверный Instagram URL'
            }
        
        content_type = self.get_content_type(url)
        
        if content_type == 'unknown':
            return {
                'success': False,
                'error': 'Не удалось определить тип контента'
            }
        
        try:
            # Выполняем скачивание в отдельном потоке, так как parth-dl синхронный
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self._download_sync,
                url,
                content_type
            )
            
            return result
            
        except Exception as e:
            logger.exception("Ошибка при скачивании Instagram контента: {}", e)
            return {
                'success': False,
                'error': f'Ошибка скачивания: {str(e)}',
                'type': content_type
            }
    
    def _download_sync(self, url: str, content_type: str) -> Dict[str, any]:
        """
        Синхронное скачивание (вызывается из executor)
        
        Args:
            url: Instagram URL
            content_type: Тип контента
            
        Returns:
            Словарь с результатами скачивания
        """
        import os
        import shutil
        
        # Создаем постоянную временную директорию (не удаляется автоматически)
        temp_dir = tempfile.mkdtemp(prefix="instagram_dl_")
        temp_path = Path(temp_dir)
        original_cwd = Path.cwd()
        
        try:
            # Меняем рабочую директорию на временную
            os.chdir(temp_path)
            
            # Получаем информацию о контенте
            info = self.downloader.get_info(url)
            
            if not info:
                # Удаляем временную директорию при ошибке
                shutil.rmtree(temp_dir, ignore_errors=True)
                return {
                    'success': False,
                    'error': 'Не удалось получить информацию о контенте',
                    'type': content_type
                }
            
            # Скачиваем медиа (parth-dl скачивает в текущую директорию)
            result = self.downloader.download(url)
            
            # Ищем скачанные файлы в временной директории
            media_files = []
            for ext in ['*.mp4', '*.avi', '*.mov', '*.webm', '*.jpg', '*.jpeg', '*.png', '*.webp', '*.gif']:
                media_files.extend(temp_path.glob(ext))
            
            # Сортируем по времени создания
            media_files.sort(key=lambda x: x.stat().st_mtime)
            
            if not media_files:
                # Удаляем временную директорию, если файлы не найдены
                shutil.rmtree(temp_dir, ignore_errors=True)
                return {
                    'success': False,
                    'error': 'Медиафайлы не найдены после скачивания',
                    'type': content_type
                }
            
            # Конвертируем в абсолютные пути
            media_paths = [str(f.absolute()) for f in media_files]
            
            # Извлекаем метаданные из info, если доступны
            caption = ""
            username = ""
            
            if isinstance(info, dict):
                caption = info.get('caption', '') or info.get('description', '')
                username = info.get('username', '') or info.get('author', '')
            elif isinstance(info, str):
                # Если info - это строка, пытаемся извлечь данные
                caption = info
            
            return {
                'success': True,
                'type': content_type,
                'media_paths': media_paths,  # Пути к файлам (абсолютные)
                'caption': caption,
                'username': username,
                'temp_dir': temp_dir  # Сохраняем путь к временной директории для последующего удаления
            }
            
        except Exception as e:
            logger.exception("Ошибка в _download_sync: {}", e)
            # Удаляем временную директорию при ошибке
            shutil.rmtree(temp_dir, ignore_errors=True)
            return {
                'success': False,
                'error': str(e),
                'type': content_type
            }
        finally:
            # Возвращаем рабочую директорию
            os.chdir(original_cwd)
    
    async def close(self) -> None:
        """Закрытие сервиса (если требуется)"""
        # parth-dl не требует явного закрытия
        pass

