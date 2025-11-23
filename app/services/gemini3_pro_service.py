"""Сервис для работы с Gemini 3 Pro через Replicate API"""
from __future__ import annotations

import asyncio
import base64
import re
from typing import Optional, List, TYPE_CHECKING

import httpx
from bs4 import BeautifulSoup
from loguru import logger

from ..config import settings

if TYPE_CHECKING:
    from .openai_service import OpenAIService


class Gemini3ProTimeoutError(TimeoutError):
    """Исключение для таймаута генерации через Gemini 3 Pro"""
    def __init__(self, prediction_id: str) -> None:
        super().__init__("Gemini 3 Pro generation timed out")
        self.prediction_id = prediction_id


class Gemini3ProService:
    """Сервис для работы с Gemini 3 Pro через Replicate API"""
    BASE_URL = "https://api.replicate.com"
    MODEL_NAME = "google/gemini-3-pro"

    def __init__(self, api_key: Optional[str] = None, openai_service: Optional["OpenAIService"] = None) -> None:
        self._api_key = api_key or settings.replicate_api_key
        if not self._api_key:
            raise RuntimeError("Replicate API key (REPLICATE_API_KEY) не задан.")
        
        self._headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=300, headers=self._headers)
        self._openai_service = openai_service  # Для fallback парсинга через GPT
        logger.info("Gemini3ProService инициализирован")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def _download_web_page_text(self, url: str) -> str:
        """
        Скачивает веб-страницу и извлекает из неё текстовое содержимое с помощью BeautifulSoup.
        Если BeautifulSoup не справляется, использует GPT как fallback.
        Используется для чтения статей и других веб-страниц, так как модель не имеет доступа к интернету.
        
        Args:
            url: URL веб-страницы для скачивания
            
        Returns:
            Извлеченный текст из веб-страницы
            
        Raises:
            RuntimeError: При ошибке скачивания или парсинга
        """
        try:
            logger.info(f"Скачивание веб-страницы для извлечения текста: {url}")
            
            # Устанавливаем User-Agent для корректной работы с сайтами
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            
            # Скачиваем страницу
            response = await self._client.get(url, headers=headers, timeout=30.0, follow_redirects=True)
            response.raise_for_status()
            
            html_content = response.text
            
            # Пытаемся парсить с помощью BeautifulSoup
            try:
                soup = BeautifulSoup(html_content, 'lxml')
                
                # Удаляем ненужные элементы (скрипты, стили, навигация и т.д.)
                for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'iframe', 'noscript']):
                    element.decompose()
                
                # Пытаемся найти основной контент в семантических тегах
                main_content = None
                
                # Приоритет: article > main > body
                article = soup.find('article')
                if article:
                    main_content = article
                    logger.debug("Найден тег <article>")
                else:
                    main_tag = soup.find('main')
                    if main_tag:
                        main_content = main_tag
                        logger.debug("Найден тег <main>")
                    else:
                        # Если нет article или main, используем body, но удаляем навигацию и футеры
                        body = soup.find('body')
                        if body:
                            # Удаляем типичные элементы навигации из body
                            for element in body.find_all(['nav', 'header', 'footer', 'aside']):
                                element.decompose()
                            main_content = body
                            logger.debug("Используется тег <body>")
                
                if not main_content:
                    # Если ничего не найдено, используем весь soup
                    main_content = soup
                    logger.warning("Не найдены семантические теги, используется весь документ")
                
                # Извлекаем текст
                text = main_content.get_text(separator='\n', strip=True)
                
                # Очищаем от лишних пробелов и переносов строк
                lines = [line.strip() for line in text.split('\n') if line.strip()]
                text = '\n\n'.join(lines)
                
                # Проверяем качество извлеченного текста
                if len(text) < 100:  # Слишком мало текста - возможно, парсинг не удался
                    logger.warning(f"BeautifulSoup извлек мало текста ({len(text)} символов), пробуем GPT fallback")
                    raise ValueError("Недостаточно текста извлечено BeautifulSoup")
                
                # Ограничиваем размер текста (до 100k символов)
                max_chars = 100000
                if len(text) > max_chars:
                    text = text[:max_chars] + "\n\n[Текст обрезан из-за ограничения размера]"
                    logger.warning(f"Текст веб-страницы обрезан до {max_chars} символов")
                
                logger.info(f"Извлечено {len(text)} символов текста из веб-страницы (BeautifulSoup)")
                return text
                
            except (ValueError, Exception) as parse_exc:
                # Если BeautifulSoup не справился, пробуем GPT как fallback
                logger.warning(f"BeautifulSoup не справился с парсингом {url}: {parse_exc}, пробуем GPT fallback")
                if self._openai_service:
                    return await self._parse_with_gpt_fallback(html_content, url)
                else:
                    # Если GPT недоступен, пробрасываем ошибку
                    raise RuntimeError(f"Не удалось извлечь текст из веб-страницы. BeautifulSoup не справился, а GPT недоступен: {parse_exc}") from parse_exc
            
        except httpx.HTTPStatusError as exc:
            logger.error(f"Ошибка скачивания веб-страницы {url}: {exc.response.status_code}")
            raise RuntimeError(f"Не удалось скачать веб-страницу: HTTP {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            logger.error(f"Ошибка подключения при скачивании веб-страницы {url}: {exc}")
            raise RuntimeError(f"Не удалось подключиться к URL: {exc}") from exc
        except RuntimeError:
            # Пробрасываем RuntimeError как есть
            raise
        except Exception as exc:
            logger.exception(f"Неожиданная ошибка при обработке веб-страницы {url}: {exc}")
            raise RuntimeError(f"Ошибка обработки веб-страницы: {exc}") from exc

    async def _parse_with_gpt_fallback(self, html_content: str, url: str) -> str:
        """
        Использует GPT для извлечения текста из HTML как fallback, если BeautifulSoup не справился.
        
        Args:
            html_content: HTML содержимое страницы
            url: URL страницы (для контекста)
            
        Returns:
            Извлеченный текст из веб-страницы
        """
        if not self._openai_service:
            raise RuntimeError("GPT fallback недоступен: OpenAIService не инициализирован")
        
        logger.info(f"Использование GPT для парсинга веб-страницы: {url}")
        
        # Ограничиваем размер HTML для GPT (максимум 200k символов, чтобы уложиться в лимиты)
        max_html_chars = 200000
        if len(html_content) > max_html_chars:
            html_content = html_content[:max_html_chars]
            logger.warning(f"HTML обрезан до {max_html_chars} символов для GPT")
        
        prompt = f"""Извлеки основной текстовый контент из следующего HTML кода веб-страницы.
        
URL страницы: {url}

Важно:
- Извлеки только основной текстовый контент статьи/страницы
- Игнорируй навигацию, футеры, рекламу, скрипты, стили
- Сохрани структуру текста (абзацы, заголовки)
- Не добавляй свои комментарии или объяснения
- Верни только чистый текст

HTML код:
{html_content}"""

        try:
            messages = [
                {"role": "system", "content": "Ты помощник для извлечения текстового контента из HTML. Извлекай только основной текст, игнорируя навигацию, рекламу и служебные элементы."},
                {"role": "user", "content": prompt}
            ]
            
            extracted_text = await self._openai_service.chat_completion(
                messages=messages,
                model="gpt-4o-mini"  # Используем более дешевую модель для парсинга
            )
            
            # Ограничиваем размер результата
            max_chars = 100000
            if len(extracted_text) > max_chars:
                extracted_text = extracted_text[:max_chars] + "\n\n[Текст обрезан из-за ограничения размера]"
                logger.warning(f"Текст, извлеченный GPT, обрезан до {max_chars} символов")
            
            logger.info(f"GPT извлек {len(extracted_text)} символов текста из веб-страницы")
            return extracted_text.strip()
            
        except Exception as exc:
            logger.exception(f"Ошибка при парсинге через GPT: {exc}")
            raise RuntimeError(f"Не удалось извлечь текст через GPT: {exc}") from exc

    async def _download_and_convert_to_data_uri(
        self,
        url: str,
        max_size_mb: float = 1.0,
    ) -> str:
        """
        Скачивает файл по URL и конвертирует в data URI.
        Используется для небольших файлов (< 1MB), так как модель не имеет доступа к интернету.
        
        Args:
            url: URL файла для скачивания
            max_size_mb: Максимальный размер файла в MB для конвертации в data URI
            
        Returns:
            Data URI строка (data:mime/type;base64,...)
            
        Raises:
            RuntimeError: При ошибке скачивания или если файл слишком большой
        """
        try:
            logger.info(f"Скачивание файла для конвертации в data URI: {url}")
            # Скачиваем файл
            response = await self._client.get(url, timeout=30.0)
            response.raise_for_status()
            
            # Проверяем размер
            content_length = response.headers.get("content-length")
            if content_length:
                size_mb = int(content_length) / (1024 * 1024)
                if size_mb > max_size_mb:
                    raise RuntimeError(
                        f"Файл слишком большой для data URI ({size_mb:.2f} MB > {max_size_mb} MB). "
                        f"Используйте прямой URL для файлов больше {max_size_mb} MB."
                    )
            
            # Определяем MIME тип
            content_type = response.headers.get("content-type", "application/octet-stream")
            
            # Конвертируем в base64
            file_data = response.content
            base64_data = base64.b64encode(file_data).decode("utf-8")
            
            # Формируем data URI
            data_uri = f"data:{content_type};base64,{base64_data}"
            
            logger.info(f"Файл успешно конвертирован в data URI (размер: {len(file_data)} bytes)")
            return data_uri
            
        except httpx.HTTPStatusError as exc:
            logger.error(f"Ошибка скачивания файла {url}: {exc.response.status_code}")
            raise RuntimeError(f"Не удалось скачать файл по URL: {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            logger.error(f"Ошибка подключения при скачивании файла {url}: {exc}")
            raise RuntimeError(f"Не удалось подключиться к URL файла: {exc}") from exc
        except Exception as exc:
            logger.exception(f"Неожиданная ошибка при скачивании файла {url}: {exc}")
            raise RuntimeError(f"Ошибка обработки файла: {exc}") from exc

    async def _process_media_urls(
        self,
        urls: List[str],
        max_size_mb: float = 1.0,
    ) -> List[str]:
        """
        Обрабатывает список URL медиафайлов.
        Для небольших файлов (< 1MB) скачивает и конвертирует в data URI.
        Для больших файлов оставляет URL как есть (Replicate API должен сам скачать).
        
        Args:
            urls: Список URL файлов
            max_size_mb: Максимальный размер для конвертации в data URI
            
        Returns:
            Список data URI или URL (в зависимости от размера)
        """
        processed_urls = []
        
        for url in urls:
            try:
                # Пытаемся скачать и конвертировать
                data_uri = await self._download_and_convert_to_data_uri(url, max_size_mb)
                processed_urls.append(data_uri)
                logger.info(f"URL конвертирован в data URI: {url[:50]}...")
            except RuntimeError as exc:
                error_msg = str(exc)
                # Если файл слишком большой, используем URL как есть
                if "слишком большой" in error_msg.lower():
                    logger.info(f"Файл слишком большой, используем URL напрямую: {url}")
                    processed_urls.append(url)
                else:
                    # Для других ошибок пробрасываем исключение
                    logger.warning(f"Не удалось обработать URL {url}, используем как есть: {exc}")
                    processed_urls.append(url)
        
        return processed_urls

    async def generate(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        videos: Optional[List[str]] = None,
        audio: Optional[str] = None,
        system_instruction: Optional[str] = None,
        thinking_level: Optional[str] = None,
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_output_tokens: int = 65535,
    ) -> str:
        """
        Генерирует ответ через Gemini 3 Pro через Replicate API.
        
        Важно: Модель не имеет доступа к интернету, поэтому:
        - Файлы по URL автоматически скачиваются на сервере
        - Для небольших файлов (< 1MB) они конвертируются в data URI
        - Для больших файлов используются прямые URL (Replicate API должен сам скачать)
        - URL веб-страниц в промпте автоматически скачиваются, текст извлекается и добавляется к промпту
        
        Args:
            prompt: Текст промпта для модели (обязательный).
                   Может содержать URL веб-страниц - они будут автоматически прочитаны.
            images: Список URL изображений (максимум 10, каждое до 7MB).
                   Должны быть прямыми ссылками на файлы, а не на веб-страницы.
            videos: Список URL видео (максимум 10, каждое до 45 минут).
                   Должны быть прямыми ссылками на файлы, а не на веб-страницы.
            audio: URL аудио файла (максимум 1, до 8.4 часов).
                  Должен быть прямой ссылкой на файл, а не на веб-страницу.
            system_instruction: Системная инструкция для управления поведением модели
            thinking_level: Уровень мышления для рассуждений (low или high)
            temperature: Температура выборки между 0 и 2 (по умолчанию 1.0)
            top_p: Параметр nucleus sampling (по умолчанию 0.95)
            max_output_tokens: Максимальное количество токенов для генерации (по умолчанию 65535)
            
        Returns:
            Сгенерированный текст ответа
            
        Raises:
            RuntimeError: При ошибке генерации
            Gemini3ProTimeoutError: При таймауте генерации
        """
        url = f"{self.BASE_URL}/v1/models/{self.MODEL_NAME}/predictions"
        
        # Проверяем, есть ли в промпте URL веб-страниц, которые нужно прочитать
        # Извлекаем URL из текста промпта (более гибкий паттерн)
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+[^\s<>"{}|\\^`\[\].,!?;:]'
        urls_in_prompt = re.findall(url_pattern, prompt)
        
        # Также пробуем более простой паттерн, если первый не нашел ничего
        if not urls_in_prompt:
            url_pattern_simple = r'https?://[^\s]+'
            urls_in_prompt = re.findall(url_pattern_simple, prompt)
        
        logger.info(f"Найдено URL в промпте: {len(urls_in_prompt)} - {urls_in_prompt}")
        
        # Обрабатываем URL веб-страниц: скачиваем и извлекаем текст
        web_page_texts = []
        for url_in_prompt in urls_in_prompt:
            # Очищаем URL от возможных завершающих символов
            url_in_prompt = url_in_prompt.rstrip('.,!?;:')
            
            # Проверяем, не является ли это уже медиафайлом (изображение, видео, аудио)
            is_media = any(url_in_prompt.lower().endswith(ext) for ext in [
                '.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.svg',
                '.mp4', '.avi', '.mov', '.webm', '.mkv', '.flv', '.wmv',
                '.mp3', '.wav', '.ogg', '.flac', '.m4a', '.aac', '.wma'
            ])
            
            if not is_media:
                try:
                    logger.info(f"Обнаружен URL веб-страницы в промпте: {url_in_prompt}")
                    page_text = await self._download_web_page_text(url_in_prompt)
                    if page_text and len(page_text.strip()) > 0:
                        web_page_texts.append(f"\n\n--- Содержимое страницы {url_in_prompt} ---\n{page_text}\n--- Конец содержимого ---\n")
                        logger.info(f"Успешно извлечен текст из {url_in_prompt} ({len(page_text)} символов)")
                    else:
                        logger.warning(f"Текст из {url_in_prompt} пуст или слишком короткий")
                except Exception as exc:
                    logger.exception(f"Не удалось скачать веб-страницу {url_in_prompt}: {exc}")
                    # Продолжаем работу, просто не добавляем текст страницы
        
        # Добавляем текст веб-страниц к промпту
        if web_page_texts:
            prompt = prompt + "\n\n" + "\n".join(web_page_texts)
            logger.info(f"Добавлен текст из {len(web_page_texts)} веб-страниц к промпту. Длина финального промпта: {len(prompt)} символов")
        else:
            logger.warning("Не удалось извлечь текст ни из одной веб-страницы. Промпт будет отправлен без содержимого страниц.")
        
        # Обрабатываем медиафайлы: скачиваем небольшие файлы и конвертируем в data URI
        # так как модель не имеет доступа к интернету
        processed_images = None
        processed_videos = None
        processed_audio = None
        
        if images:
            logger.info(f"Обработка {len(images)} изображений...")
            processed_images = await self._process_media_urls(images, max_size_mb=1.0)
        
        if videos:
            logger.info(f"Обработка {len(videos)} видео...")
            # Для видео используем больший лимит (7MB согласно документации)
            processed_videos = await self._process_media_urls(videos, max_size_mb=7.0)
        
        if audio:
            logger.info("Обработка аудио...")
            # Для аудио используем больший лимит (8.4 часа согласно документации, но для data URI ограничим размером)
            try:
                processed_audio = await self._download_and_convert_to_data_uri(audio, max_size_mb=1.0)
            except RuntimeError as exc:
                if "слишком большой" in str(exc).lower():
                    logger.info("Аудио файл слишком большой, используем URL напрямую")
                    processed_audio = audio
                else:
                    raise
        
        input_data = {
            "prompt": prompt,
            "temperature": temperature,
            "top_p": top_p,
            "max_output_tokens": max_output_tokens,
        }
        
        if processed_images:
            input_data["images"] = processed_images
        if processed_videos:
            input_data["videos"] = processed_videos
        if processed_audio:
            input_data["audio"] = processed_audio
        if system_instruction:
            input_data["system_instruction"] = system_instruction
        if thinking_level:
            input_data["thinking_level"] = thinking_level
        
        payload = {
            "input": input_data,
        }

        logger.info(f"Запуск генерации Gemini 3 Pro через Replicate")
        logger.info(f"Модель: {self.MODEL_NAME}")
        logger.info(f"Промпт: {prompt}")
        logger.debug(f"Параметры: {payload}")

        try:
            logger.info("Отправка запроса на создание предсказания...")
            create_response = await self._client.post(url, json=payload)
            create_response.raise_for_status()
            create_data = create_response.json()
            
            logger.info(f"Ответ на создание: {create_data}")
            
            prediction_id = create_data.get("id")
            if not prediction_id:
                logger.error(f"Replicate не вернул prediction ID: {create_data}")
                raise RuntimeError("Replicate не вернул ID предсказания")
            
            logger.info(f"Prediction ID: {prediction_id}")
            
            # Ожидаем завершения генерации
            result = await self._wait_for_result(prediction_id)
            
            # Результат - это массив строк, объединяем их
            if isinstance(result, list):
                return "".join(result)
            return str(result)
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка Replicate API {exc.response.status_code}: {error_text}")
            try:
                error_data = exc.response.json()
                error_msg = error_data.get("detail", error_text)
            except Exception:
                error_msg = error_text
            raise RuntimeError(f"Ошибка Replicate API: {error_msg}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к Replicate API: {}", exc)
            raise RuntimeError(f"Ошибка подключения к Replicate API: {exc}") from exc
        except RuntimeError:
            # Пробрасываем RuntimeError как есть (уже содержит понятное сообщение)
            raise
        except Exception as exc:
            logger.exception("Неожиданная ошибка Replicate API: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка Replicate API: {exc}") from exc

    async def _wait_for_result(
        self,
        prediction_id: str,
        max_attempts: int = 120,
        check_interval: int = 2,
    ) -> List[str]:
        """
        Ожидает завершения генерации и возвращает результат.
        
        Args:
            prediction_id: ID предсказания
            max_attempts: Максимальное количество попыток проверки
            check_interval: Интервал между проверками в секундах
            
        Returns:
            Результат генерации (массив строк)
            
        Raises:
            Gemini3ProTimeoutError: При таймауте ожидания
            RuntimeError: При ошибке генерации
        """
        logger.info(f"Ожидание результата для prediction_id: {prediction_id}")
        
        for attempt in range(max_attempts):
            await asyncio.sleep(check_interval)
            
            logger.info(f"Проверка статуса, попытка {attempt + 1}/{max_attempts}...")
            get_url = f"{self.BASE_URL}/v1/predictions/{prediction_id}"
            response = await self._client.get(get_url)
            response.raise_for_status()
            data = response.json()
            
            status = data.get("status")
            logger.info(f"Попытка {attempt + 1}/{max_attempts}, статус: {status}")
            
            if status == "succeeded":
                output = data.get("output")
                if output is not None:
                    logger.info(f"Генерация завершена успешно")
                    return output
                logger.warning("Статус succeeded, но нет output")
                raise RuntimeError("Gemini 3 Pro не вернул результат")
            
            elif status == "failed":
                error = data.get("error", "Неизвестная ошибка")
                logger.error(f"Генерация завершилась с ошибкой: {status} - {error}")
                # Формируем более понятное сообщение об ошибке
                if "invalid" in error.lower() or "E006" in error:
                    error_msg = (
                        "Ошибка: Неверный формат входных данных.\n\n"
                        "Важно: Модель Gemini 3 Pro не имеет доступа к интернету и не может читать URL напрямую.\n\n"
                        "Возможные причины:\n"
                        "• URL веб-страницы вместо прямого URL файла (например, https://example.com/article вместо https://example.com/image.jpg)\n"
                        "• URL изображения недоступен или не является прямой ссылкой на изображение\n"
                        "• URL видео недоступен или не является прямой ссылкой на видео\n"
                        "• URL аудио недоступен или не является прямой ссылкой на аудио\n"
                        "• Размер файла превышает допустимый лимит\n"
                        "• Файл требует авторизации для доступа\n\n"
                        f"Техническая ошибка: {error}"
                    )
                else:
                    error_msg = f"Ошибка генерации: {error}"
                raise RuntimeError(error_msg)
            
            elif status == "canceled":
                logger.warning("Генерация была отменена")
                raise RuntimeError("Генерация была отменена")
            
            elif status in {"starting", "processing"}:
                logger.debug("Предсказание в процессе...")
                continue
            
            else:
                logger.warning(f"Неизвестный статус: {status}")
                continue
        
        # Таймаут
        logger.warning(f"Таймаут ожидания результата для prediction_id: {prediction_id}")
        raise Gemini3ProTimeoutError(prediction_id)

