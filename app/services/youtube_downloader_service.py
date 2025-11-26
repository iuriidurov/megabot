"""Сервис для скачивания видео с YouTube"""
from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from typing import Optional, Dict, List

from loguru import logger

try:
    import yt_dlp
except ImportError:
    yt_dlp = None
    logger.warning("yt-dlp не установлен. YouTube downloader будет недоступен.")


class YouTubeDownloaderService:
    """Сервис для скачивания видео с YouTube"""
    
    # Паттерны для определения YouTube URL
    YOUTUBE_PATTERN = re.compile(
        r'(?:https?://)?(?:www\.)?(?:youtube\.com/(?:watch\?v=|embed/|v/|shorts/)|youtu\.be/)([a-zA-Z0-9_-]{11})',
        re.IGNORECASE
    )
    
    PLAYLIST_PATTERN = re.compile(
        r'(?:https?://)?(?:www\.)?youtube\.com/(?:playlist\?list=|watch\?v=.*&list=)([a-zA-Z0-9_-]+)',
        re.IGNORECASE
    )
    
    def __init__(self) -> None:
        """Инициализация сервиса"""
        if yt_dlp is None:
            raise RuntimeError("yt-dlp не установлен. Установите: pip install yt-dlp")
        
        logger.info("YouTubeDownloaderService инициализирован")
    
    def is_youtube_url(self, url: str) -> bool:
        """
        Проверяет, является ли URL ссылкой на YouTube
        
        Args:
            url: URL для проверки
            
        Returns:
            True, если это YouTube URL
        """
        if not url or not isinstance(url, str):
            return False
        
        return bool(self.YOUTUBE_PATTERN.search(url) or self.PLAYLIST_PATTERN.search(url))
    
    def get_video_id(self, url: str) -> Optional[str]:
        """
        Извлекает ID видео из YouTube URL
        
        Args:
            url: YouTube URL
            
        Returns:
            ID видео или None
        """
        match = self.YOUTUBE_PATTERN.search(url)
        if match:
            return match.group(1)
        return None
    
    def is_playlist(self, url: str) -> bool:
        """
        Проверяет, является ли URL плейлистом
        
        Args:
            url: YouTube URL
            
        Returns:
            True, если это плейлист
        """
        return bool(self.PLAYLIST_PATTERN.search(url))
    
    async def download_video(
        self,
        url: str,
        quality: str = "best",
        audio_only: bool = False
    ) -> Dict[str, any]:
        """
        Скачивает видео с YouTube
        
        Args:
            url: YouTube URL
            quality: Качество видео ('best', 'worst', '720p', '1080p', и т.д.)
            audio_only: Если True, скачивает только аудио
            
        Returns:
            Словарь с информацией о скачанном контенте:
            {
                'success': bool,
                'video_path': Optional[str],  # Путь к скачанному файлу
                'title': Optional[str],  # Название видео
                'duration': Optional[int],  # Длительность в секундах
                'thumbnail': Optional[str],  # Путь к превью
                'error': Optional[str]
            }
        """
        if not self.is_youtube_url(url):
            return {
                'success': False,
                'error': 'Неверный YouTube URL'
            }
        
        # Проверяем, не плейлист ли это
        if self.is_playlist(url):
            return {
                'success': False,
                'error': 'Плейлисты пока не поддерживаются. Отправьте ссылку на отдельное видео.'
            }
        
        try:
            # Выполняем скачивание в отдельном потоке, так как yt-dlp синхронный
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self._download_sync,
                url,
                quality,
                audio_only
            )
            
            return result
            
        except Exception as e:
            logger.exception("Ошибка при скачивании YouTube видео: {}", e)
            return {
                'success': False,
                'error': f'Ошибка скачивания: {str(e)}'
            }
    
    def _download_sync(
        self,
        url: str,
        quality: str,
        audio_only: bool
    ) -> Dict[str, any]:
        """
        Синхронное скачивание (вызывается из executor)
        
        Args:
            url: YouTube URL
            quality: Качество видео
            audio_only: Скачивать только аудио
            
        Returns:
            Словарь с результатами скачивания
        """
        import os
        import shutil
        
        # Создаем временную директорию
        temp_dir = tempfile.mkdtemp(prefix="youtube_dl_")
        temp_path = Path(temp_dir)
        
        try:
            logger.info(f"[YouTube Download] Начало скачивания: {url}")
            logger.info(f"[YouTube Download] Временная директория: {temp_dir}")
            
            # Упрощенный подход: используем простой формат без склеивания
            # Приоритет: лучший MP4, затем лучшее качество в любом формате
            format_string = 'best[ext=mp4]/best'
            ydl_opts = {
                'format': format_string,  # Простой формат - лучший MP4 или лучшее качество
                'outtmpl': str(temp_path / '%(id)s.%(ext)s'),  # Имя файла = ID видео
                'noplaylist': True,  # Не скачивать плейлисты
                'quiet': True,
                'no_warnings': True,
            }
            
            logger.info(f"[YouTube Download] Формат выбора (упрощенный): {format_string}")
            
            # Скачиваем видео (как в инструкции)
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                try:
                    # Получаем информацию без скачивания для проверки длины/размера
                    logger.info("[YouTube Download] Получение информации о видео...")
                    info = ydl.extract_info(url, download=False)
                    
                    if not info:
                        logger.error("[YouTube Download] Не удалось получить информацию о видео")
                        shutil.rmtree(temp_dir, ignore_errors=True)
                        return {
                            'success': False,
                            'error': 'Не удалось получить информацию о видео'
                        }
                    
                    # Логируем доступные форматы
                    formats = info.get('formats', [])
                    logger.info(f"[YouTube Download] Доступно форматов: {len(formats)}")
                    if formats:
                        # Логируем первые несколько форматов для диагностики
                        mp4_formats = [f for f in formats if f.get('ext') == 'mp4']
                        logger.info(f"[YouTube Download] MP4 форматов доступно: {len(mp4_formats)}")
                        if mp4_formats:
                            best_mp4 = mp4_formats[0]
                            logger.info(f"[YouTube Download] Пример MP4 формата: format_id={best_mp4.get('format_id', 'unknown')}, "
                                      f"vcodec={best_mp4.get('vcodec', 'unknown')}, "
                                      f"acodec={best_mp4.get('acodec', 'unknown')}, "
                                      f"filesize={best_mp4.get('filesize', 0) / (1024*1024):.2f} MB" if best_mp4.get('filesize') else "filesize=unknown")
                    
                    logger.info(f"[YouTube Download] Название: {info.get('title', 'unknown')}")
                    logger.info(f"[YouTube Download] Длительность: {info.get('duration', 0)} сек")
                    logger.info(f"[YouTube Download] Разрешение: {info.get('width', 'unknown')}x{info.get('height', 'unknown')}")
                    
                    # Скачиваем
                    logger.info("[YouTube Download] Начало скачивания файла...")
                    ydl.download([url])
                    logger.info("[YouTube Download] Скачивание завершено")
                    
                    # Логируем все файлы в временной директории для диагностики
                    logger.info(f"[YouTube Download] Файлы в временной директории {temp_dir}:")
                    for file_path in temp_path.iterdir():
                        if file_path.is_file():
                            file_size = file_path.stat().st_size
                            logger.info(f"[YouTube Download]   - {file_path.name}: {file_size} bytes ({file_size / 1024:.2f} KB)")
                            # Проверяем первые байты файла, чтобы понять, что это
                            try:
                                with open(file_path, 'rb') as f:
                                    first_bytes = f.read(100)
                                    if first_bytes.startswith(b'<!DOCTYPE') or first_bytes.startswith(b'<html') or first_bytes.startswith(b'<HTML'):
                                        logger.warning(f"[YouTube Download]   ⚠️ Файл {file_path.name} похож на HTML, а не на видео!")
                                    elif first_bytes.startswith(b'<?xml'):
                                        logger.warning(f"[YouTube Download]   ⚠️ Файл {file_path.name} похож на XML!")
                                    elif file_path.suffix.lower() in ['.mp4', '.webm', '.mkv']:
                                        # Проверяем, что это действительно видео
                                        # MP4 может начинаться с разных атомов (ftyp, moov, mdat и т.д.)
                                        # WebM начинается с 1a45dfa3
                                        is_valid_video = (
                                            first_bytes.startswith(b'ftyp') or  # MP4 стандартный
                                            first_bytes.startswith(b'moov') or  # MP4 альтернативный
                                            first_bytes.startswith(b'mdat') or  # MP4 альтернативный
                                            first_bytes.startswith(b'\x00\x00\x00') or  # MP4 может начинаться с размера
                                            first_bytes.startswith(b'\x1a\x45\xdf\xa3')  # WebM
                                        )
                                        if is_valid_video:
                                            logger.info(f"[YouTube Download]   ✅ Файл {file_path.name} похож на валидное видео")
                                        else:
                                            # Логируем первые байты для диагностики
                                            hex_bytes = ' '.join(f'{b:02x}' for b in first_bytes[:20])
                                            logger.warning(f"[YouTube Download]   ⚠️ Файл {file_path.name} имеет расширение видео, но не начинается с ожидаемых байтов. Первые байты: {hex_bytes}")
                            except Exception as check_exc:
                                logger.warning(f"[YouTube Download]   Не удалось проверить содержимое {file_path.name}: {check_exc}")
                    
                    # Возвращаем путь к скачанному файлу используя prepare_filename
                    filename = ydl.prepare_filename(info)
                    video_path = filename
                    video_file = Path(video_path)
                    
                    logger.info(f"[YouTube Download] Ожидаемый путь к файлу (prepare_filename): {video_path}")
                    
                    # Проверяем, что файл существует
                    if not video_file.exists():
                        logger.warning(f"[YouTube Download] Файл не найден по prepare_filename: {video_path}")
                        # Если файл не найден по prepare_filename, ищем по ID и другим возможным именам
                        video_id = info.get('id', '')
                        logger.info(f"[YouTube Download] Ищем файл по video_id: {video_id}")
                        
                        # Ищем все возможные файлы видео
                        found_files = []
                        for ext in ['mp4', 'webm', 'mkv', 'm4a', 'webm']:
                            potential_file = temp_path / f"{video_id}.{ext}"
                            if potential_file.exists():
                                found_files.append(potential_file)
                                logger.info(f"[YouTube Download] Найден файл: {potential_file.name} ({potential_file.stat().st_size} bytes)")
                        
                        # Также ищем любые файлы с расширениями видео в директории
                        for file_path in temp_path.iterdir():
                            if file_path.is_file() and file_path.suffix.lower() in ['.mp4', '.webm', '.mkv', '.m4a']:
                                if file_path not in found_files:
                                    found_files.append(file_path)
                                    logger.info(f"[YouTube Download] Найден дополнительный файл: {file_path.name} ({file_path.stat().st_size} bytes)")
                        
                        if found_files:
                            # Выбираем самый большой файл (скорее всего это видео)
                            video_file = max(found_files, key=lambda f: f.stat().st_size)
                            video_path = str(video_file.absolute())
                            logger.info(f"[YouTube Download] Выбран файл: {video_file.name} ({video_file.stat().st_size} bytes)")
                        else:
                            logger.error("[YouTube Download] Не найдено ни одного видеофайла в временной директории")
                            shutil.rmtree(temp_dir, ignore_errors=True)
                            return {
                                'success': False,
                                'error': 'Видеофайл не найден после скачивания. Проверьте логи для деталей.'
                            }
                    
                    # Проверяем размер файла
                    file_size = video_file.stat().st_size
                    logger.info(f"[YouTube Download] Размер найденного файла: {file_size} bytes ({file_size / 1024:.2f} KB)")
                    
                    if file_size < 1024:  # Меньше 1 KB - файл поврежден
                        # Проверяем содержимое файла
                        try:
                            with open(video_file, 'rb') as f:
                                content = f.read(200)
                                logger.error(f"[YouTube Download] Содержимое файла (первые 200 байт): {content[:200]}")
                                if content.startswith(b'<!DOCTYPE') or content.startswith(b'<html') or content.startswith(b'<HTML'):
                                    error_msg = 'Скачался HTML файл вместо видео. Возможно, видео недоступно или требуется авторизация.'
                                elif content.startswith(b'<?xml'):
                                    error_msg = 'Скачался XML файл вместо видео. Возможно, ошибка API.'
                                else:
                                    error_msg = f'Скачанный файл слишком маленький ({file_size} bytes) и не является видео.'
                        except Exception:
                            error_msg = f'Скачанный файл слишком маленький ({file_size} bytes) и поврежден.'
                        
                        logger.error(f"[YouTube Download] {error_msg}")
                        shutil.rmtree(temp_dir, ignore_errors=True)
                        return {
                            'success': False,
                            'error': error_msg
                        }
                    
                    # Проверяем целостность файла через ffprobe (если доступен)
                    codec_info = None
                    video_codec = None
                    audio_codec = None
                    video_width = None
                    video_height = None
                    video_duration = None
                    bitrate = None
                    
                    try:
                        import subprocess
                        import json
                        logger.info("[YouTube Download] Проверка файла через ffprobe...")
                        
                        # Получаем полную информацию о видео
                        result = subprocess.run(
                            ['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name,codec_type,width,height,bit_rate', '-show_entries', 'format=duration,size,bit_rate', '-of', 'json', str(video_file)],
                            capture_output=True,
                            text=True,
                            timeout=10
                        )
                        
                        if result.returncode == 0:
                            probe_data = json.loads(result.stdout)
                            
                            # Информация о видео потоке
                            if 'streams' in probe_data:
                                for stream in probe_data['streams']:
                                    if stream.get('codec_type') == 'video':
                                        video_codec = stream.get('codec_name', 'unknown')
                                        video_width = stream.get('width')
                                        video_height = stream.get('height')
                                        bitrate = stream.get('bit_rate')
                                        logger.info(f"[YouTube Download] Видео поток: кодек={video_codec}, "
                                                  f"разрешение={video_width}x{video_height}, "
                                                  f"bitrate={int(bitrate)/1000 if bitrate else 'unknown'} kbps")
                                    elif stream.get('codec_type') == 'audio':
                                        audio_codec = stream.get('codec_name', 'unknown')
                                        logger.info(f"[YouTube Download] Аудио поток: кодек={audio_codec}")
                            
                            # Информация о контейнере
                            if 'format' in probe_data:
                                format_info = probe_data['format']
                                video_duration = format_info.get('duration')
                                format_size = format_info.get('size')
                                format_bitrate = format_info.get('bit_rate')
                                logger.info(f"[YouTube Download] Контейнер: duration={float(video_duration):.2f} сек, "
                                          f"size={int(format_size)/(1024*1024):.2f} MB, "
                                          f"bitrate={int(format_bitrate)/1000 if format_bitrate else 'unknown'} kbps")
                            
                            codec_info = video_codec
                        else:
                            logger.warning(f"[YouTube Download] ffprobe вернул код {result.returncode}: {result.stderr}")
                    except FileNotFoundError:
                        logger.warning("[YouTube Download] ffprobe не найден в PATH")
                    except Exception as probe_error:
                        logger.warning(f"[YouTube Download] Ошибка при проверке через ffprobe: {probe_error}")
                    
                    logger.info(f"[YouTube Download] Файл готов: {video_file.name}")
                    logger.info(f"[YouTube Download] Размер: {file_size / (1024 * 1024):.2f} MB ({file_size} bytes)")
                    logger.info(f"[YouTube Download] Расширение: {video_file.suffix}")
                    logger.info(f"[YouTube Download] Кодек видео: {video_codec or 'неизвестно'}")
                    logger.info(f"[YouTube Download] Кодек аудио: {audio_codec or 'неизвестно'}")
                    logger.info(f"[YouTube Download] Разрешение: {video_width}x{video_height}" if video_width and video_height else "[YouTube Download] Разрешение: неизвестно")
                    
                    # Извлекаем метаданные (используем данные из ffprobe, если доступны, иначе из info)
                    title = info.get('title', 'Video')
                    # Преобразуем длительность: сначала в float, потом в int (для округления)
                    if video_duration:
                        try:
                            duration = int(float(video_duration))
                        except (ValueError, TypeError):
                            duration = info.get('duration', 0)
                    else:
                        duration = info.get('duration', 0)
                    width = video_width or info.get('width') or info.get('resolution_width')
                    height = video_height or info.get('height') or info.get('resolution_height')
                    
                    logger.info(f"[YouTube Download] Финальные метаданные: title='{title}', duration={duration} сек, resolution={width}x{height}")
                    
                    # Скачиваем превью, если есть
                    thumbnail_path = None
                    thumbnail_url = info.get('thumbnail')
                    if thumbnail_url:
                        try:
                            import httpx
                            response = httpx.get(thumbnail_url, timeout=10.0)
                            if response.status_code == 200:
                                thumbnail_path = str(temp_path / 'thumbnail.jpg')
                                with open(thumbnail_path, 'wb') as f:
                                    f.write(response.content)
                        except Exception as e:
                            logger.warning(f"Не удалось скачать превью: {e}")
                    
                    result_data = {
                        'success': True,
                        'video_path': video_path,
                        'title': title,
                        'duration': duration,
                        'width': width,
                        'height': height,
                        'thumbnail': thumbnail_path,
                        'temp_dir': temp_dir,  # Сохраняем для последующего удаления
                        'audio_only': audio_only,
                        'video_codec': video_codec,
                        'audio_codec': audio_codec,
                        'file_size': file_size,
                    }
                    logger.info(f"[YouTube Download] Результат: {result_data}")
                    return result_data
                    
                except Exception as download_error:
                    logger.error(f"[YouTube Download] Ошибка при скачивании: {download_error}")
                    logger.exception("[YouTube Download] Детали ошибки:")
                    
                    # Если ошибка, пробуем самый простой формат
                    error_str = str(download_error).lower()
                    logger.warning("[YouTube Download] Пробуем самый простой формат: best")
                    ydl_opts['format'] = 'best'
                    logger.info(f"[YouTube Download] Fallback: новый формат: {ydl_opts['format']}")
                    try:
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl_retry:
                            logger.info("[YouTube Download] Fallback: получение информации...")
                            info = ydl_retry.extract_info(url, download=False)
                            if not info:
                                raise Exception("Не удалось получить информацию о видео")
                            logger.info("[YouTube Download] Fallback: начало скачивания...")
                            ydl_retry.download([url])
                            logger.info("[YouTube Download] Fallback: скачивание завершено")
                            filename = ydl_retry.prepare_filename(info)
                            video_path = filename
                            video_file = Path(video_path)
                            
                            if not video_file.exists():
                                video_id = info.get('id', '')
                                if video_id:
                                    for ext in ['mp4', 'webm', 'mkv']:
                                        potential_file = temp_path / f"{video_id}.{ext}"
                                        if potential_file.exists():
                                            video_file = potential_file
                                            video_path = str(potential_file.absolute())
                                            break
                            
                            if not video_file.exists():
                                raise Exception("Видеофайл не найден после скачивания")
                            
                            file_size = video_file.stat().st_size
                            if file_size < 1024:
                                raise Exception("Скачанный файл поврежден или пустой")
                            
                            # Проверяем кодек через ffprobe (если доступен)
                            video_codec = None
                            audio_codec = None
                            try:
                                import subprocess
                                import json
                                logger.info("[YouTube Download] Fallback: проверка файла через ffprobe...")
                                result = subprocess.run(
                                    ['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name,codec_type', '-of', 'json', str(video_file)],
                                    capture_output=True,
                                    text=True,
                                    timeout=10
                                )
                                if result.returncode == 0:
                                    probe_data = json.loads(result.stdout)
                                    if 'streams' in probe_data:
                                        for stream in probe_data['streams']:
                                            if stream.get('codec_type') == 'video':
                                                video_codec = stream.get('codec_name', 'unknown')
                                            elif stream.get('codec_type') == 'audio':
                                                audio_codec = stream.get('codec_name', 'unknown')
                            except Exception as probe_exc:
                                logger.warning(f"[YouTube Download] Fallback: ошибка проверки через ffprobe: {probe_exc}")
                            
                            logger.info(f"[YouTube Download] Fallback: файл готов: {video_file.name}")
                            logger.info(f"[YouTube Download] Fallback: размер: {file_size / (1024 * 1024):.2f} MB")
                            logger.info(f"[YouTube Download] Fallback: кодек видео: {video_codec or 'неизвестно'}")
                            logger.info(f"[YouTube Download] Fallback: кодек аудио: {audio_codec or 'неизвестно'}")
                            
                            title = info.get('title', 'Video')
                            duration = info.get('duration', 0)
                            width = info.get('width') or info.get('resolution_width')
                            height = info.get('height') or info.get('resolution_height')
                            
                            thumbnail_path = None
                            thumbnail_url = info.get('thumbnail')
                            if thumbnail_url:
                                try:
                                    import httpx
                                    response = httpx.get(thumbnail_url, timeout=10.0)
                                    if response.status_code == 200:
                                        thumbnail_path = str(temp_path / 'thumbnail.jpg')
                                        with open(thumbnail_path, 'wb') as f:
                                            f.write(response.content)
                                except Exception:
                                    pass
                            
                            result_data = {
                                'success': True,
                                'video_path': video_path,
                                'title': title,
                                'duration': duration,
                                'width': width,
                                'height': height,
                                'thumbnail': thumbnail_path,
                                'temp_dir': temp_dir,
                                'audio_only': audio_only,
                                'video_codec': video_codec,
                                'audio_codec': audio_codec,
                                'file_size': file_size,
                            }
                            logger.info(f"[YouTube Download] Fallback: результат: {result_data}")
                            return result_data
                    except Exception as retry_error:
                            shutil.rmtree(temp_dir, ignore_errors=True)
                            return {
                                'success': False,
                                'error': f'Не удалось скачать видео. Возможно, требуется установить ffmpeg. Ошибка: {str(retry_error)}'
                            }
                    else:
                        # Другая ошибка - пробрасываем дальше
                        raise
                
        except Exception as e:
            logger.exception(f"[YouTube Download] Критическая ошибка в _download_sync: {e}")
            shutil.rmtree(temp_dir, ignore_errors=True)
            return {
                'success': False,
                'error': str(e)
            }
    
    async def close(self) -> None:
        """Закрытие сервиса (если требуется)"""
        # yt-dlp не требует явного закрытия
        pass

