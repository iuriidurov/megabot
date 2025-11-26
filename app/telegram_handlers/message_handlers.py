from __future__ import annotations

import asyncio
import html
import json as json_lib
import re
import tempfile
from pathlib import Path

import httpx

from loguru import logger
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update, InputFile
from telegram.constants import ChatAction, ParseMode
from telegram.error import NetworkError
from telegram.ext import ContextTypes

from ..services.fal_service import FalService
from ..services.grok_service_kie import GrokServiceKie, GrokTimeoutError
from ..services.qwen_image_service import QwenImageService, QwenImageTimeoutError
from ..services.flux_replicate_service import FluxReplicateService, FluxReplicateTimeoutError
from ..services.flux_kontext_service import FluxKontextService, FluxKontextTimeoutError
from ..services.veo_service import VeoService, VeoTimeoutError
from ..services.sora2_service import Sora2Service, Sora2TimeoutError
from ..services.google_search_service import GoogleSearchService
from ..services.weather_service import WeatherService
from ..services.suno_service import SunoService, SunoTimeoutError
from ..services.seedream_service import SeedreamService, SeedreamTimeoutError
from ..services.nana_banana_pro_service import NanaBananaProService, NanaBananaProTimeoutError
from ..services.gemini3_pro_service import Gemini3ProService, Gemini3ProTimeoutError
from ..services.openrouter_service import OpenRouterService
from ..services.kling_service import KlingService, KlingTimeoutError
from ..services.wan_service import WanService, WanTimeoutError
from ..services.hailuo_service import HailuoService, HailuoTimeoutError
from ..services.seedance_service import SeedanceService, SeedanceTimeoutError
from ..services.message_classifier import ImageRequest, detect_image_request
from ..services.openai_service import OpenAIService
from ..services.instagram_downloader_service import InstagramDownloaderService
from ..services.telegram_downloader_service import TelegramDownloaderService
from ..services.youtube_downloader_service import YouTubeDownloaderService
from ..services.yandex_gpt_service import YandexGPTService
from ..services.ideogram_service import IdeogramService, IdeogramTimeoutError
from ..storage.history_repository import HistoryRepository
from ..config import settings
from .keyboards import (
    get_image_menu, get_main_menu, get_prompts_menu, get_video_menu,
    get_nana_banana_simple_menu, get_gpt_image_menu, get_grok_imagine_menu,
    get_qwen_image_menu, get_flux_menu, get_seedream_menu,
    get_veo_menu, get_sora2_menu, get_search_menu, get_kling_menu, get_wan_menu, get_hailuo_menu, get_seedance_menu, get_grok_video_menu,
    get_audio_menu, get_suno_menu, get_suno_simple_menu, get_suno_model_menu, get_suno_custom_menu, get_suno_vocal_menu, get_suno_upload_cover_menu,
    get_gemini_nana_menu, get_social_media_menu, get_ideogram_menu,
)

_URL_PATTERN = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_TRAILING_PUNCT = re.compile(r"[,\.;)\]]+$")


class MessageProcessor:
    def __init__(
        self,
        openai_service: OpenAIService,
        fal_service: FalService,
        grok_service_kie: GrokServiceKie | None = None,  # Kie.ai сервис для Grok
        qwen_image_service: QwenImageService | None = None,  # Kie.ai сервис для Qwen Image
        flux_service: FluxReplicateService | None = None,  # Replicate сервис для Flux 1.1 Pro
        flux_kontext_service: FluxKontextService | None = None,  # Replicate сервис для Flux Kontext Pro
        veo_service: VeoService | None = None,  # Kie.ai сервис для Veo 3.1
        sora2_service: Sora2Service | None = None,  # Kie.ai сервис для Sora 2
        google_search_service: GoogleSearchService | None = None,  # Google Custom Search API
        weather_service: WeatherService | None = None,  # Weather API
        suno_service: SunoService | None = None,  # Suno API
        nana_banana_pro_service: NanaBananaProService | None = None,  # Nana Banana Pro API
        gemini3_pro_service: Gemini3ProService | None = None,  # Gemini 3 Pro API
        openrouter_service: OpenRouterService | None = None,
        history_repository: HistoryRepository | None = None,
        seedream_service: SeedreamService | None = None,
        kling_service: KlingService | None = None,
        wan_service: WanService | None = None,
        hailuo_service: HailuoService | None = None,
        seedance_service: SeedanceService | None = None,
        instagram_downloader_service: InstagramDownloaderService | None = None,
        telegram_downloader_service: TelegramDownloaderService | None = None,
        youtube_downloader_service: YouTubeDownloaderService | None = None,
        yandex_gpt_service: YandexGPTService | None = None,  # Yandex GPT API
        ideogram_service: IdeogramService | None = None,  # Ideogram V3 API
    ) -> None:
        self._openai = openai_service
        self._fal = fal_service
        self._grok_kie = grok_service_kie  # Kie.ai для Grok (если доступен)
        self._qwen_image = qwen_image_service  # Kie.ai для Qwen Image (если доступен)
        self._flux = flux_service  # Replicate для Flux 1.1 Pro (если доступен)
        self._flux_kontext = flux_kontext_service  # Replicate для Flux Kontext Pro (если доступен)
        self._veo = veo_service  # Kie.ai для Veo 3.1 (если доступен)
        self._sora2 = sora2_service  # Kie.ai для Sora 2 (если доступен)
        self._google_search = google_search_service  # Google Search (если доступен)
        self._weather = weather_service  # Weather Service (если доступен)
        self._suno = suno_service  # Suno Service (если доступен)
        self._nana_banana_pro = nana_banana_pro_service  # Nana Banana Pro Service (если доступен)
        self._gemini3_pro = gemini3_pro_service  # Gemini 3 Pro Service (если доступен)
        self._openrouter = openrouter_service
        self._history = history_repository
        self._seedream = seedream_service
        self._kling = kling_service
        self._wan = wan_service
        self._hailuo = hailuo_service
        self._seedance = seedance_service
        self._instagram_downloader = instagram_downloader_service
        self._telegram_downloader = telegram_downloader_service
        self._youtube_downloader = youtube_downloader_service
        self._yandex_gpt = yandex_gpt_service
        self._ideogram = ideogram_service

    async def _handle_seedream_text(
        self,
        chat_id: int,
        message,
        prompt: str,
    ) -> None:
        if not self._seedream:
            await message.reply_text("❌ Seedream недоступен. Проверьте настройки KIE_API_KEY.")
            return
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._seedream.create_text_to_image_task(prompt=prompt)
            await message.reply_text(f"🧠 Seedream V4 запущен. Task ID: <code>{task_id}</code>", parse_mode=ParseMode.HTML)
            urls = await self._seedream.wait_for_result(task_id)
            for url in urls:
                await message.reply_photo(url, caption="Готово (Seedream V4)")
            await self._history.add_message(str(chat_id), "assistant", f"[seedream_text] {len(urls)} images")
        except SeedreamTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Seedream. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Seedream text-to-image failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать изображение Seedream: {exc}")

    async def _handle_seedream_edit(
        self,
        chat_id: int,
        message,
        prompt: str,
        image_urls: list[str],
    ) -> None:
        if not self._seedream:
            await message.reply_text("❌ Seedream недоступен. Проверьте настройки KIE_API_KEY.")
            return
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._seedream.create_edit_task(prompt=prompt, image_urls=image_urls)
            await message.reply_text(f"🛠 Seedream Edit запущен. Task ID: <code>{task_id}</code>", parse_mode=ParseMode.HTML)
            urls = await self._seedream.wait_for_result(task_id)
            for url in urls:
                await message.reply_photo(url, caption="Готово (Seedream V4 Edit)")
            await self._history.add_message(str(chat_id), "assistant", f"[seedream_edit] {len(urls)} images")
        except SeedreamTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Seedream. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Seedream edit failed: {}", exc)
            await message.reply_text(f"❌ Не удалось отредактировать изображение Seedream: {exc}")

    async def _start_ideogram_text_to_image_generation(
        self,
        chat_id: int,
        message,
        params: dict,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Запускает генерацию Ideogram text-to-image с отображением итогового выбора"""
        prompt = params.get("prompt", "")
        style = params.get("style", "AUTO")
        image_size = params.get("image_size", "square_hd")
        num_images = params.get("num_images", "1")
        negative_prompt = params.get("negative_prompt", "")
        
        # Формируем итоговый выбор
        summary = "✅ <b>Итоговый выбор:</b>\n\n"
        summary += f"✅ Промпт: {prompt}\n"
        summary += f"✅ Стиль изображения: {style}\n"
        summary += f"✅ Формат изображения: {image_size}\n"
        summary += f"✅ Количество изображений: {num_images}\n"
        if negative_prompt:
            summary += f"✅ Чего не должно быть на изображении: {negative_prompt}\n"
        
        await message.reply_text(
            f"{summary}\n"
            "Отправляю запрос на генерацию. На это уйдет 1-2 минуты. Скоро пришлю ваше изображение.",
            parse_mode=ParseMode.HTML,
        )
        
        # Сохраняем последнее сгенерированное изображение для возможности редактирования
        context.chat_data["ideogram_last_generated_image"] = None
        
        # Запускаем генерацию
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._ideogram.create_text_to_image_task(
                prompt=prompt,
                style=style,
                image_size=image_size,
                num_images=num_images,
                negative_prompt=negative_prompt if negative_prompt else None,
            )
            urls = await self._ideogram.wait_for_result(task_id)
            
            # Сохраняем первое изображение для возможности редактирования
            if urls:
                context.chat_data["ideogram_last_generated_image"] = urls[0]
            
            # Отправляем изображения с обработкой таймаутов
            for i, url in enumerate(urls):
                try:
                    await message.reply_photo(url, caption="Готово (Ideogram V3)")
                except Exception as send_exc:  # noqa: BLE001
                    # Если таймаут при отправке, пробуем отправить ссылку
                    error_str = str(send_exc).lower()
                    if "timeout" in error_str or "timed out" in error_str:
                        logger.warning(f"Таймаут при отправке фото Ideogram, отправляю ссылку: {url}")
                        try:
                            await message.reply_text(
                                f"🖼️ <b>Изображение {i+1} готово</b>\n\n"
                                f"<a href=\"{url}\">Открыть изображение</a>",
                                parse_mode=ParseMode.HTML,
                                disable_web_page_preview=False,
                            )
                        except Exception as link_exc:  # noqa: BLE001
                            logger.exception("Не удалось отправить ссылку на изображение: {}", link_exc)
                            await message.reply_text(f"🖼️ Изображение {i+1} готово: {url}")
                    else:
                        logger.exception("Ошибка при отправке фото Ideogram: {}", send_exc)
                        await message.reply_text(f"❌ Не удалось отправить изображение {i+1}: {send_exc}")
            
            # Показываем кнопки после генерации
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Да", callback_data="ideogram_repeat:yes")],
                [InlineKeyboardButton("Нет", callback_data="ideogram_repeat:no")],
                [InlineKeyboardButton("Хочу изменить изображение", callback_data="ideogram_edit_last")],
            ])
            await message.reply_text(
                "Ваше изображение готово. Хотите повторить с новым промптом?",
                reply_markup=keyboard,
            )
            
            await self._history.add_message(str(chat_id), "assistant", f"[ideogram_text_to_image] {len(urls)} images")
        except IdeogramTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Ideogram. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ideogram text-to-image failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать изображение Ideogram: {exc}")

    async def _start_ideogram_remix_generation(
        self,
        chat_id: int,
        message,
        params: dict,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Запускает генерацию Ideogram remix (редактирование)"""
        prompt = params.get("prompt", "").strip()
        image_url = params.get("image_url", "").strip()
        num_images = params.get("num_images", "1")
        
        # Проверяем, что все параметры есть
        if not prompt:
            await message.reply_text("❌ Ошибка: промпт не указан. Пожалуйста, укажите промпт для редактирования.")
            logger.error("Ideogram remix: промпт пустой")
            return
        
        if not image_url:
            await message.reply_text("❌ Ошибка: изображение не загружено. Пожалуйста, загрузите изображение.")
            logger.error("Ideogram remix: image_url пустой")
            return
        
        logger.info(f"Ideogram remix: prompt='{prompt}', image_url='{image_url[:100]}...', num_images={num_images}")
        
        # Формируем итоговый выбор
        summary = "✅ <b>Итоговый выбор:</b>\n\n"
        summary += "✅ Изображение загружено\n"
        summary += f"✅ Промпт: {prompt}\n"
        summary += f"✅ Количество изображений: {num_images}\n"
        
        await message.reply_text(
            f"{summary}\n"
            "Отправляю запрос на генерацию. На это уйдет 1-2 минуты. Скоро пришлю ваше изображение.",
            parse_mode=ParseMode.HTML,
        )
        
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            # Используем меньший strength (0.5 вместо 0.8 по умолчанию) для более заметных изменений
            task_id = await self._ideogram.create_remix_task(
                prompt=prompt,
                image_url=image_url,
                num_images=num_images,
                strength=0.5,  # Меньше strength = больше изменений по промпту
            )
            logger.info(f"Ideogram remix task created: task_id={task_id}, prompt='{prompt[:100]}...'")
            urls = await self._ideogram.wait_for_result(task_id)
            
            # Сохраняем первое изображение для возможности дальнейшего редактирования
            if urls:
                context.chat_data["ideogram_last_generated_image"] = urls[0]
            
            # Отправляем изображения с обработкой таймаутов
            for i, url in enumerate(urls):
                try:
                    await message.reply_photo(url, caption="Готово (Ideogram V3 Remix)")
                except Exception as send_exc:  # noqa: BLE001
                    # Если таймаут при отправке, пробуем отправить ссылку
                    error_str = str(send_exc).lower()
                    if "timeout" in error_str or "timed out" in error_str:
                        logger.warning(f"Таймаут при отправке фото Ideogram Remix, отправляю ссылку: {url}")
                        try:
                            await message.reply_text(
                                f"🖼️ <b>Изображение {i+1} готово</b>\n\n"
                                f"<a href=\"{url}\">Открыть изображение</a>",
                                parse_mode=ParseMode.HTML,
                                disable_web_page_preview=False,
                            )
                        except Exception as link_exc:  # noqa: BLE001
                            logger.exception("Не удалось отправить ссылку на изображение: {}", link_exc)
                            await message.reply_text(f"🖼️ Изображение {i+1} готово: {url}")
                    else:
                        logger.exception("Ошибка при отправке фото Ideogram Remix: {}", send_exc)
                        await message.reply_text(f"❌ Не удалось отправить изображение {i+1}: {send_exc}")
            
            # Показываем кнопки после генерации
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Новое изображение", callback_data="ideogram_remix_new")],
                [InlineKeyboardButton("Отредактировать это", callback_data="ideogram_remix_edit_this")],
                [InlineKeyboardButton("Отредактировать другое", callback_data="ideogram_remix_edit_other")],
                [InlineKeyboardButton("Вернуться в меню", callback_data="ideogram_remix_back")],
            ])
            await message.reply_text(
                "Ваше изображение готово. Что делаем дальше?",
                reply_markup=keyboard,
            )
            
            await self._history.add_message(str(chat_id), "assistant", f"[ideogram_remix] {len(urls)} images")
        except IdeogramTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Ideogram. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ideogram remix failed: {}", exc)
            await message.reply_text(f"❌ Не удалось отредактировать изображение Ideogram: {exc}")

    async def _start_ideogram_character_generation(
        self,
        chat_id: int,
        message,
        params: dict,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Запускает генерацию Ideogram character (создание AI-персонажа)"""
        prompt = params.get("prompt", "")
        reference_image_url = params.get("reference_image_url", "")
        style = params.get("style", "AUTO")
        image_size = params.get("image_size", "square_hd")
        num_images = params.get("num_images", "1")
        negative_prompt = params.get("negative_prompt", "")
        
        # Формируем итоговый выбор
        summary = "✅ <b>Итоговый выбор:</b>\n\n"
        summary += "✅ Изображение загружено\n"
        summary += f"✅ Промпт: {prompt}\n"
        summary += f"✅ Стиль изображения: {style}\n"
        summary += f"✅ Формат изображения: {image_size}\n"
        summary += f"✅ Количество изображений: {num_images}\n"
        if negative_prompt:
            summary += f"✅ Чего не должно быть на изображении: {negative_prompt}\n"
        
        await message.reply_text(
            f"{summary}\n"
            "Отправляю запрос на генерацию. На это уйдет 1-2 минуты. Скоро пришлю ваше изображение.",
            parse_mode=ParseMode.HTML,
        )
        
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._ideogram.create_character_task(
                prompt=prompt,
                reference_image_urls=[reference_image_url],
                style=style,
                image_size=image_size,
                num_images=num_images,
                negative_prompt=negative_prompt if negative_prompt else None,
            )
            urls = await self._ideogram.wait_for_result(task_id)
            
            # Сохраняем первое изображение для возможности редактирования
            if urls:
                context.chat_data["ideogram_last_character_image"] = urls[0]
            
            # Отправляем изображения с обработкой таймаутов
            for i, url in enumerate(urls):
                try:
                    await message.reply_photo(url, caption="Готово (Ideogram V3 Character)")
                except Exception as send_exc:  # noqa: BLE001
                    # Если таймаут при отправке, пробуем отправить ссылку
                    error_str = str(send_exc).lower()
                    if "timeout" in error_str or "timed out" in error_str:
                        logger.warning(f"Таймаут при отправке фото Ideogram Character, отправляю ссылку: {url}")
                        try:
                            await message.reply_text(
                                f"🖼️ <b>Изображение {i+1} готово</b>\n\n"
                                f"<a href=\"{url}\">Открыть изображение</a>",
                                parse_mode=ParseMode.HTML,
                                disable_web_page_preview=False,
                            )
                        except Exception as link_exc:  # noqa: BLE001
                            logger.exception("Не удалось отправить ссылку на изображение: {}", link_exc)
                            await message.reply_text(f"🖼️ Изображение {i+1} готово: {url}")
                    else:
                        logger.exception("Ошибка при отправке фото Ideogram Character: {}", send_exc)
                        await message.reply_text(f"❌ Не удалось отправить изображение {i+1}: {send_exc}")
            
            # Показываем кнопки после генерации
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Новый AI-персонаж", callback_data="ideogram_char_new")],
                [InlineKeyboardButton("Редактирование AI-персонажа", callback_data="ideogram_char_edit")],
            ])
            await message.reply_text(
                "Ваше изображение готово. Что делаем дальше?",
                reply_markup=keyboard,
            )
            
            await self._history.add_message(str(chat_id), "assistant", f"[ideogram_character] {len(urls)} images")
        except IdeogramTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Ideogram. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ideogram character failed: {}", exc)
            await message.reply_text(f"❌ Не удалось создать AI-персонаж Ideogram: {exc}")

    async def _start_ideogram_character_edit_generation(
        self,
        chat_id: int,
        message,
        params: dict,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Запускает генерацию Ideogram character-edit (изменение AI-персонажа)"""
        prompt = params.get("prompt", "")
        character_image_url = params.get("character_image_url", "")
        reference_image_url = params.get("reference_image_url", "")
        num_images = params.get("num_images", "1")
        
        # Для character-edit нужна маска, но в API документации не указано, как её получить
        # Используем то же изображение как маску (временное решение)
        # В реальности маска должна быть загружена пользователем, но для упрощения используем то же изображение
        mask_url = params.get("mask_url", character_image_url)
        
        # Формируем итоговый выбор
        summary = "✅ <b>Итоговый выбор:</b>\n\n"
        summary += "✅ AI-персонаж загружен\n"
        summary += "✅ Референсное изображение загружено\n"
        summary += f"✅ Промпт: {prompt}\n"
        summary += f"✅ Стиль: {params.get('style', 'AUTO')}\n"
        summary += f"✅ Количество изображений: {num_images}\n"
        
        await message.reply_text(
            f"{summary}\n"
            "Отправляю запрос на генерацию. На это уйдет 1-2 минуты. Скоро пришлю ваше изображение.",
            parse_mode=ParseMode.HTML,
        )
        
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._ideogram.create_character_edit_task(
                prompt=prompt,
                image_url=character_image_url,
                mask_url=mask_url,
                reference_image_urls=[reference_image_url],
                num_images=num_images,
            )
            urls = await self._ideogram.wait_for_result(task_id)
            
            # Сохраняем первое изображение для возможности дальнейшего редактирования
            if urls:
                context.chat_data["ideogram_last_character_image"] = urls[0]
            
            # Отправляем изображения с обработкой таймаутов
            for i, url in enumerate(urls):
                try:
                    await message.reply_photo(url, caption="Готово (Ideogram V3 Character Edit)")
                except Exception as send_exc:  # noqa: BLE001
                    # Если таймаут при отправке, пробуем отправить ссылку
                    error_str = str(send_exc).lower()
                    if "timeout" in error_str or "timed out" in error_str:
                        logger.warning(f"Таймаут при отправке фото Ideogram Character Edit, отправляю ссылку: {url}")
                        try:
                            await message.reply_text(
                                f"🖼️ <b>Изображение {i+1} готово</b>\n\n"
                                f"<a href=\"{url}\">Открыть изображение</a>",
                                parse_mode=ParseMode.HTML,
                                disable_web_page_preview=False,
                            )
                        except Exception as link_exc:  # noqa: BLE001
                            logger.exception("Не удалось отправить ссылку на изображение: {}", link_exc)
                            await message.reply_text(f"🖼️ Изображение {i+1} готово: {url}")
                    else:
                        logger.exception("Ошибка при отправке фото Ideogram Character Edit: {}", send_exc)
                        await message.reply_text(f"❌ Не удалось отправить изображение {i+1}: {send_exc}")
            
            # Показываем кнопки после генерации
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Продолжить", callback_data="ideogram_char_edit_continue")],
                [InlineKeyboardButton("Вернуться в меню", callback_data="ideogram_char_edit_back")],
            ])
            await message.reply_text(
                "Ваше изображение готово. Что делаем дальше?",
                reply_markup=keyboard,
            )
            
            await self._history.add_message(str(chat_id), "assistant", f"[ideogram_character_edit] {len(urls)} images")
        except IdeogramTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Ideogram. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ideogram character-edit failed: {}", exc)
            await message.reply_text(f"❌ Не удалось изменить AI-персонаж Ideogram: {exc}")

    async def _start_ideogram_character_remix_generation(
        self,
        chat_id: int,
        message,
        params: dict,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Запускает генерацию Ideogram character-remix (ремикс AI-персонажа)"""
        prompt = params.get("prompt", "")
        character_image_url = params.get("character_image_url", "")
        reference_image_url = params.get("reference_image_url", "")
        style = params.get("style", "AUTO")
        image_size = params.get("image_size", "square_hd")
        num_images = params.get("num_images", "1")
        
        # Формируем итоговый выбор
        summary = "✅ <b>Итоговый выбор:</b>\n\n"
        summary += "✅ AI-персонаж загружен\n"
        summary += "✅ Референсное изображение загружено\n"
        summary += f"✅ Промпт: {prompt}\n"
        summary += f"✅ Стиль: {style}\n"
        summary += f"✅ Количество изображений: {num_images}\n"
        
        await message.reply_text(
            f"{summary}\n"
            "Отправляю запрос на генерацию. На это уйдет 1-2 минуты. Скоро пришлю ваше изображение.",
            parse_mode=ParseMode.HTML,
        )
        
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._ideogram.create_character_remix_task(
                prompt=prompt,
                image_url=character_image_url,
                reference_image_urls=[reference_image_url],
                style=style,
                image_size=image_size,
                num_images=num_images,
            )
            urls = await self._ideogram.wait_for_result(task_id)
            
            # Сохраняем первое изображение для возможности дальнейшего редактирования
            if urls:
                context.chat_data["ideogram_last_character_image"] = urls[0]
            
            # Отправляем изображения с обработкой таймаутов
            for i, url in enumerate(urls):
                try:
                    await message.reply_photo(url, caption="Готово (Ideogram V3 Character Remix)")
                except Exception as send_exc:  # noqa: BLE001
                    # Если таймаут при отправке, пробуем отправить ссылку
                    error_str = str(send_exc).lower()
                    if "timeout" in error_str or "timed out" in error_str:
                        logger.warning(f"Таймаут при отправке фото Ideogram Character Remix, отправляю ссылку: {url}")
                        try:
                            await message.reply_text(
                                f"🖼️ <b>Изображение {i+1} готово</b>\n\n"
                                f"<a href=\"{url}\">Открыть изображение</a>",
                                parse_mode=ParseMode.HTML,
                                disable_web_page_preview=False,
                            )
                        except Exception as link_exc:  # noqa: BLE001
                            logger.exception("Не удалось отправить ссылку на изображение: {}", link_exc)
                            await message.reply_text(f"🖼️ Изображение {i+1} готово: {url}")
                    else:
                        logger.exception("Ошибка при отправке фото Ideogram Character Remix: {}", send_exc)
                        await message.reply_text(f"❌ Не удалось отправить изображение {i+1}: {send_exc}")
            
            # Показываем кнопки после генерации
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Продолжить", callback_data="ideogram_char_remix_continue")],
                [InlineKeyboardButton("Вернуться в меню", callback_data="ideogram_char_remix_back")],
            ])
            await message.reply_text(
                "Ваше изображение готово. Что делаем дальше?",
                reply_markup=keyboard,
            )
            
            await self._history.add_message(str(chat_id), "assistant", f"[ideogram_character_remix] {len(urls)} images")
        except IdeogramTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Ideogram. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ideogram character-remix failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сделать ремикс AI-персонажа Ideogram: {exc}")

    async def _handle_flux_app_single_image(
        self,
        chat_id: int,
        message,
        prompt: str,
        image_url: str,
        model_name: str,
        app_title: str,
        context: ContextTypes.DEFAULT_TYPE | None = None,
    ) -> None:
        """Универсальный обработчик для Flux Kontext apps с одним изображением на входе."""
        if not self._flux_kontext:
            await message.reply_text("❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.")
            return

        await message.reply_text(f"🎨 Отправляю изображение в {app_title}...")

        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_PHOTO)

            input_data: dict[str, object] = {"input_image": image_url}

            # Общие параметры, которые могут быть полезны для разных приложений
            aspect_ratio = self._extract_param(prompt, "aspect_ratio", [], "")
            if aspect_ratio:
                input_data["aspect_ratio"] = aspect_ratio

            output_format = self._extract_param(prompt, "output_format", [], "")
            if output_format:
                input_data["output_format"] = output_format

            # Дополнительные параметры для конкретных приложений
            if model_name == "flux-kontext-apps/change-haircut":
                # Сначала проверяем chat_data (параметры, выбранные через кнопки)
                haircut = None
                hair_color = None
                if context and "flux_haircut_params" in context.chat_data:
                    params = context.chat_data.get("flux_haircut_params", {})
                    haircut = params.get("haircut")
                    hair_color = params.get("hair_color")
                
                # Если параметры не найдены в chat_data, пытаемся извлечь из промпта
                if not haircut:
                    haircut = self._extract_param(prompt, "haircut", [], "")
                if not hair_color:
                    hair_color = self._extract_param(prompt, "hair_color", [], "")
                
                gender = self._extract_param(prompt, "gender", [], "")

                # haircut передаём как есть (там много допустимых значений)
                if haircut:
                    input_data["haircut"] = haircut
                
                # Формируем промпт на основе выбранных параметров
                prompt_parts = []
                if haircut:
                    prompt_parts.append(f"Give them a {haircut} haircut")
                if hair_color:
                    if prompt_parts:
                        prompt_parts.append(f"with {hair_color} colored hair")
                    else:
                        prompt_parts.append(f"Give them {hair_color} colored hair")
                
                if prompt_parts:
                    input_data["prompt"] = ". ".join(prompt_parts) + "."

                # Нормализация gender: поддерживаем русский ввод
                if gender:
                    gender_lower = gender.lower()
                    gender_map = {
                        "женщина": "female",
                        "женский": "female",
                        "девушка": "female",
                        "мужчина": "male",
                        "мужской": "male",
                        "парень": "male",
                    }
                    normalized_gender = gender_map.get(gender_lower, gender)
                    if normalized_gender in {"none", "male", "female"}:
                        input_data["gender"] = normalized_gender

                # Обработка hair_color
                if hair_color:
                    # Если hair_color выбран через кнопки, он уже в правильном формате (английское название)
                    # Проверяем, был ли он выбран через кнопки
                    from_chat_data = False
                    if context and "flux_haircut_params" in context.chat_data:
                        params = context.chat_data.get("flux_haircut_params", {})
                        if params.get("hair_color") == hair_color:
                            from_chat_data = True
                    
                    if from_chat_data:
                        # Прямо добавляем, так как он уже в правильном формате
                        input_data["hair_color"] = hair_color
                    else:
                        # Нормализация hair_color: простое сопоставление русских цветовых слов
                        hc_lower = hair_color.lower()
                        hair_color_map = {
                            "черные": "Black",
                            "черный": "Black",
                            "чёрные": "Black",
                            "чёрный": "Black",
                            "черные волосы": "Black",
                            "белые": "White",
                            "белый": "White",
                            "седые": "Silver",
                            "седой": "Silver",
                            "рыжие": "Red",
                            "рыжий": "Red",
                            "каштановые": "Chestnut",
                            "каштановый": "Chestnut",
                            "русые": "Light Brown",
                            "русый": "Light Brown",
                            "светлые": "Blonde",
                            "блондинка": "Blonde",
                            "блондин": "Blonde",
                            "темные": "Dark Brown",
                            "темный": "Dark Brown",
                        }
                        normalized_hair = hair_color_map.get(hc_lower, hair_color)
                        # Если значение входит в допустимый список — передаём его
                        allowed_hair = {
                            "No change",
                            "Random",
                            "Blonde",
                            "Brunette",
                            "Black",
                            "Dark Brown",
                            "Medium Brown",
                            "Light Brown",
                            "Auburn",
                            "Copper",
                            "Red",
                            "Strawberry Blonde",
                            "Platinum Blonde",
                            "Silver",
                            "White",
                            "Blue",
                            "Purple",
                            "Pink",
                            "Green",
                            "Blue-Black",
                            "Golden Blonde",
                            "Honey Blonde",
                            "Caramel",
                            "Chestnut",
                            "Mahogany",
                            "Burgundy",
                            "Jet Black",
                            "Ash Brown",
                            "Ash Blonde",
                            "Titanium",
                            "Rose Gold",
                        }
                        if normalized_hair in allowed_hair:
                            input_data["hair_color"] = normalized_hair

            if model_name == "flux-kontext-apps/portrait-series":
                background = self._extract_param(prompt, "background", [], "")
                if background:
                    input_data["background"] = background
                num_images_str = self._extract_param(prompt, "num_images", [], "")
                if num_images_str.isdigit():
                    input_data["num_images"] = int(num_images_str)

            if model_name == "flux-kontext-apps/iconic-locations":
                iconic_location = self._extract_param(prompt, "iconic_location", [], "")
                if iconic_location:
                    input_data["iconic_location"] = iconic_location
                elif prompt and prompt.strip():
                    # Если параметр не найден, используем весь промпт как локацию
                    input_data["iconic_location"] = prompt.strip()

            # safety_tolerance и seed, если указаны
            safety = self._extract_param(prompt, "safety_tolerance", [], "")
            if safety.isdigit():
                input_data["safety_tolerance"] = int(safety)
            seed = self._extract_param(prompt, "seed", [], "")
            if seed.isdigit():
                input_data["seed"] = int(seed)

            urls = await self._flux_kontext.run_app_multi_output(model_name, input_data)

            if not urls:
                await message.reply_text(f"❌ Не удалось получить результат из {app_title}.")
                return

            caption = f"🎨 {app_title}"
            first = True
            
            # Для flux_change_haircut и flux_iconic_locations добавляем кнопки под первым фото
            reply_markup = None
            if model_name == "flux-kontext-apps/change-haircut" and context:
                # Сохраняем URL фото для возможности продолжить с тем же фото
                if "flux_haircut_params" in context.chat_data:
                    photo_url = context.chat_data["flux_haircut_params"].get("photo")
                    if photo_url:
                        # Создаем кнопки
                        keyboard = InlineKeyboardMarkup(
                            [
                                [
                                    InlineKeyboardButton("🔄 Продолжить с тем же фото", callback_data="flux_haircut_continue_same_photo"),
                                ],
                                [
                                    InlineKeyboardButton("📸 Изменить фото", callback_data="flux_haircut_reset"),
                                ],
                            ]
                        )
                        reply_markup = keyboard
            elif model_name == "flux-kontext-apps/iconic-locations" and context:
                # Сохраняем URL фото для возможности продолжить фотосессию
                if "flux_iconic_locations_params" in context.chat_data:
                    photo_url = context.chat_data["flux_iconic_locations_params"].get("photo")
                    if photo_url:
                        # Создаем кнопки
                        keyboard = InlineKeyboardMarkup(
                            [
                                [
                                    InlineKeyboardButton("📸 Продолжить фотосессию", callback_data="flux_iconic_location_continue"),
                                ],
                                [
                                    InlineKeyboardButton("⬅️ Вернуться в меню", callback_data="flux_iconic_location_back_to_menu"),
                                ],
                            ]
                        )
                        reply_markup = keyboard
            
            for url in urls:
                if first and reply_markup:
                    await message.reply_photo(photo=url, caption=caption, reply_markup=reply_markup)
                else:
                    await message.reply_photo(photo=url, caption=caption if first else None)
                first = False

            await self._history.add_message(str(chat_id), "assistant", f"[flux_app:{model_name}] {len(urls)} images")

        except FluxKontextTimeoutError as exc:
            await message.reply_text(
                f"⏳ Обработка в {app_title} заняла слишком много времени. Prediction ID: <code>{exc.prediction_id}</code>",
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Flux app '%s' failed: %s", model_name, exc)
            await message.reply_text(f"❌ Не удалось обработать изображение через {app_title}: {exc}")

    async def _handle_flux_multi_image(
        self,
        chat_id: int,
        message,
        prompt: str,
        image_url_1: str,
        image_url_2: str,
    ) -> None:
        """Обрабатывает запрос для FLUX Multi Image (два изображения + промпт)."""
        if not self._flux_kontext:
            await message.reply_text("❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.")
            return

        await message.reply_text("🎨 Комбинирую два изображения через FLUX Multi Image...")

        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_PHOTO)

            input_data: dict[str, object] = {
                "prompt": prompt or "Combine both images in a coherent way",
                "input_image_1": image_url_1,
                "input_image_2": image_url_2,
            }

            aspect_ratio = self._extract_param(prompt, "aspect_ratio", [], "")
            if aspect_ratio:
                input_data["aspect_ratio"] = aspect_ratio

            output_format = self._extract_param(prompt, "output_format", [], "")
            if output_format:
                input_data["output_format"] = output_format

            safety = self._extract_param(prompt, "safety_tolerance", [], "")
            if safety.isdigit():
                input_data["safety_tolerance"] = int(safety)

            seed = self._extract_param(prompt, "seed", [], "")
            if seed.isdigit():
                input_data["seed"] = int(seed)

            url = await self._flux_kontext.run_app_single_output(
                "flux-kontext-apps/multi-image-kontext-max",
                input_data,
            )

            await message.reply_photo(
                photo=url,
                caption="🎨 FLUX Multi Image — результат комбинирования двух изображений",
            )
            await self._history.add_message(str(chat_id), "assistant", f"[flux_app:multi_image] {url}")

        except FluxKontextTimeoutError as exc:
            await message.reply_text(
                f"⏳ Обработка в FLUX Multi Image заняла слишком много времени. Prediction ID: <code>{exc.prediction_id}</code>",
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Flux Multi Image failed: %s", exc)
            await message.reply_text(f"❌ Не удалось комбинировать изображения через FLUX Multi Image: {exc}")

    async def _handle_wan_text(
        self,
        chat_id: int,
        message,
        prompt: str,
    ) -> None:
        if not self._wan:
            await message.reply_text("❌ WAN 2.5 недоступен. Проверьте настройки KIE_API_KEY.")
            return
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._wan.create_text_to_video_task(prompt=prompt)
            await message.reply_text(f"🎬 WAN 2.5 запущен. Task ID: <code>{task_id}</code>", parse_mode=ParseMode.HTML)
            video_url = await self._wan.wait_for_result(task_id)
            await message.reply_video(video_url, caption="Готово (WAN 2.5)")
            await self._history.add_message(str(chat_id), "assistant", f"[wan_text] {video_url}")
        except WanTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата WAN. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("WAN text-to-video failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать видео WAN: {exc}")

    async def _handle_wan_image(
        self,
        chat_id: int,
        message,
        prompt: str,
        image_url: str,
    ) -> None:
        if not self._wan:
            await message.reply_text("❌ WAN 2.5 недоступен. Проверьте настройки KIE_API_KEY.")
            return
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._wan.create_image_to_video_task(prompt=prompt, image_url=image_url)
            await message.reply_text(f"🖼️ WAN 2.5 Image-to-Video запущен. Task ID: <code>{task_id}</code>", parse_mode=ParseMode.HTML)
            video_url = await self._wan.wait_for_result(task_id)
            await message.reply_video(video_url, caption="Готово (WAN 2.5 Image-to-Video)")
            await self._history.add_message(str(chat_id), "assistant", f"[wan_image] {video_url}")
        except WanTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата WAN. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("WAN image-to-video failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать видео WAN: {exc}")

    async def _handle_grok_text_video(
        self,
        chat_id: int,
        message,
        prompt: str,
    ) -> None:
        """Обрабатывает запрос на генерацию видео из текста через Grok Imagine."""
        if not self._grok_kie:
            await message.reply_text("❌ Grok Imagine API недоступен. Проверьте настройки.")
            return

        await message.reply_text("🎥 Генерирую видео Grok Imagine из текста...")

        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_VIDEO)

            # Парсинг параметров из промпта
            aspect_ratio = self._extract_param(prompt, "aspect_ratio", ["2:3", "3:2", "1:1"], "2:3")
            mode = self._extract_param(prompt, "mode", ["fun", "normal", "spicy"], "normal")

            task_id = await self._grok_kie.generate_text_to_video(
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                mode=mode,
            )
            await message.reply_text(
                f"✅ Задача на генерацию видео Grok Imagine создана. Task ID: <code>{task_id}</code>\nОжидайте, это может занять до 5 минут.",
                parse_mode=ParseMode.HTML,
            )

            video_url = await self._grok_kie.wait_for_result(task_id)

            if video_url:
                await message.reply_video(
                    video=video_url,
                    caption=f"🎥 Видео Grok Imagine (text-to-video)\nTask ID: <code>{task_id}</code>",
                    parse_mode=ParseMode.HTML,
                )
                await self._history.add_message(str(chat_id), "assistant", f"[grok_video] {video_url}")
            else:
                await message.reply_text("❌ Не удалось получить URL видео Grok Imagine.")

        except GrokTimeoutError as e:
            await message.reply_text(
                f"❌ Генерация видео Grok Imagine заняла слишком много времени. Task ID: <code>{e.task_id}</code>\n"
                "Попробуйте позже или с другим промптом.",
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:
            logger.exception("Grok Imagine text-to-video failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать видео Grok Imagine: {exc}")

    async def _handle_grok_image_video(
        self,
        chat_id: int,
        message,
        prompt: str,
        image_url: str | None,
    ) -> None:
        """Обрабатывает запрос на генерацию видео из изображения через Grok Imagine."""
        if not self._grok_kie:
            await message.reply_text("❌ Grok Imagine API недоступен. Проверьте настройки.")
            return

        await message.reply_text("🎥 Генерирую видео Grok Imagine из изображения...")

        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_VIDEO)

            # Парсинг параметров из промпта
            task_id_param = self._extract_param(prompt, "task_id", [], "")
            index = int(self._extract_param(prompt, "index", ["0", "1", "2", "3", "4", "5"], "0"))
            mode = self._extract_param(prompt, "mode", ["fun", "normal", "spicy"], "normal")

            if task_id_param:
                # Используем task_id изображения Grok
                grok_task_id = await self._grok_kie.generate_image_to_video(
                    prompt=prompt,
                    task_id=task_id_param,
                    index=index,
                    mode=mode,
                )
            elif image_url:
                # Используем URL изображения
                grok_task_id = await self._grok_kie.generate_image_to_video(
                    prompt=prompt,
                    image_urls=[image_url],
                    mode=mode,
                )
            else:
                await message.reply_text("❌ Необходимо указать либо изображение, либо task_id изображения Grok.")
                return

            await message.reply_text(
                f"✅ Задача на генерацию видео Grok Imagine создана. Task ID: <code>{grok_task_id}</code>\nОжидайте, это может занять до 5 минут.",
                parse_mode=ParseMode.HTML,
            )

            video_url = await self._grok_kie.wait_for_result(grok_task_id)

            if video_url:
                await message.reply_video(
                    video=video_url,
                    caption=f"🎥 Видео Grok Imagine (image-to-video)\nTask ID: <code>{grok_task_id}</code>",
                    parse_mode=ParseMode.HTML,
                )
                await self._history.add_message(str(chat_id), "assistant", f"[grok_video] {video_url}")
            else:
                await message.reply_text("❌ Не удалось получить URL видео Grok Imagine.")

        except GrokTimeoutError as e:
            await message.reply_text(
                f"❌ Генерация видео Grok Imagine заняла слишком много времени. Task ID: <code>{e.task_id}</code>\n"
                "Попробуйте позже или с другим промптом.",
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:
            logger.exception("Grok Imagine image-to-video failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать видео Grok Imagine: {exc}")

    async def _send_long_message_in_chunks(self, message, text: str, header: str = "", parse_mode: ParseMode = ParseMode.HTML) -> None:
        """
        Отправляет длинное сообщение частями, если оно превышает лимит Telegram.
        
        Args:
            message: Объект сообщения Telegram
            text: Текст для отправки
            header: Заголовок сообщения (опционально)
            parse_mode: Режим парсинга (HTML или None)
        """
        # Telegram лимит: 4096 символов для HTML-сообщений
        # Оставляем запас для заголовка и форматирования
        max_length = 4000
        
        # Экранируем HTML-теги в ответе, чтобы избежать ошибок парсинга
        escaped_text = text
        if parse_mode == ParseMode.HTML:
            # Заменяем HTML-теги на переносы строк или удаляем их
            escaped_text = re.sub(r'<br\s*/?>', '\n', escaped_text, flags=re.IGNORECASE)
            escaped_text = re.sub(r'</?p[^>]*>', '\n', escaped_text, flags=re.IGNORECASE)
            escaped_text = re.sub(r'</?div[^>]*>', '\n', escaped_text, flags=re.IGNORECASE)
            # Экранируем оставшиеся HTML-теги
            escaped_text = html.escape(escaped_text)
            # Убираем лишние переносы строк
            escaped_text = re.sub(r'\n{3,}', '\n\n', escaped_text)
        
        # Формируем полное сообщение с заголовком
        if header:
            full_message = f"{header}{escaped_text}"
        else:
            full_message = escaped_text
        
        try:
            if len(full_message) > max_length:
                # Разбиваем на части
                if header:
                    await message.reply_text(
                        header,
                        parse_mode=parse_mode,
                    )
                
                # Разбиваем текст на части по предложениям/абзацам
                parts = []
                current_part = ""
                
                # Разбиваем по абзацам (двойной перенос строки)
                paragraphs = escaped_text.split('\n\n')
                
                for para in paragraphs:
                    if len(current_part) + len(para) + 2 > max_length:
                        if current_part:
                            parts.append(current_part.strip())
                        current_part = para
                    else:
                        if current_part:
                            current_part += '\n\n' + para
                        else:
                            current_part = para
                
                if current_part:
                    parts.append(current_part.strip())
                
                # Отправляем каждую часть
                for i, part in enumerate(parts, 1):
                    if len(parts) > 1:
                        part = f"<i>(Часть {i}/{len(parts)})</i>\n\n{part}" if parse_mode == ParseMode.HTML else f"(Часть {i}/{len(parts)})\n\n{part}"
                    await message.reply_text(
                        part,
                        parse_mode=parse_mode,
                    )
                    # Небольшая задержка между частями
                    if i < len(parts):
                        await asyncio.sleep(0.5)
            else:
                await message.reply_text(
                    full_message,
                    parse_mode=parse_mode,
                )
        except NetworkError as network_exc:
            logger.exception("Network error while sending message: {}", network_exc)
            # Пробуем отправить упрощенное сообщение
            try:
                error_msg = "✅ Генерация завершена, но возникла проблема с отправкой полного ответа.\n\nПопробуйте запросить ответ еще раз или сократить запрос."
                if header:
                    error_msg = f"{header}{error_msg}"
                await message.reply_text(
                    error_msg,
                    parse_mode=parse_mode,
                )
            except Exception:
                logger.exception("Failed to send error message")
        except Exception as send_exc:
            logger.exception("Error sending message: {}", send_exc)
            # Пробуем отправить упрощенное сообщение
            try:
                error_msg = f"✅ Генерация завершена, но возникла ошибка при отправке ответа: {send_exc}"
                if header:
                    error_msg = f"{header}{error_msg}"
                await message.reply_text(
                    error_msg,
                    parse_mode=parse_mode,
                )
            except Exception:
                logger.exception("Failed to send error message")

    async def _handle_yandex_gpt_request(
        self,
        chat_id: int,
        message,
        prompt: str,
    ) -> None:
        """
        Обрабатывает запрос к Yandex GPT.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            prompt: Текст промпта
        """
        if not self._yandex_gpt:
            await message.reply_text("❌ Yandex GPT недоступен. Проверьте настройки YANDEX_API_KEY и YANDEX_FOLDER_ID.")
            return
        
        await message.chat.send_action(action=ChatAction.TYPING)
        
        try:
            # Отправляем запрос в Yandex GPT
            response = await self._yandex_gpt.ask(prompt)
            
            # Сохраняем в историю
            await self._history.add_message(str(chat_id), "user", prompt)
            await self._history.add_message(str(chat_id), "assistant", response)
            
            # Отправляем ответ пользователю
            header = "🤖 <b>Yandex GPT</b>\n\n"
            await self._send_long_message_in_chunks(message, response, header=header, parse_mode=ParseMode.HTML)
            
        except Exception as exc:  # noqa: BLE001
            logger.exception("Yandex GPT request failed: {}", exc)
            await message.reply_text(f"❌ Ошибка при обработке запроса Yandex GPT: {str(exc)}")

    async def _handle_gemini3_pro_request(
        self,
        chat_id: int,
        message,
        prompt: str,
        images: list[str] | None = None,
        videos: list[str] | None = None,
        audio: str | None = None,
        use_web_search: bool = False,
    ) -> None:
        """
        Обрабатывает запрос к Gemini 3 Pro.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            prompt: Текст промпта
            images: Список URL изображений (опционально)
            videos: Список URL видео (опционально)
            audio: URL аудио файла (опционально)
            use_web_search: Если True, сначала собирает материалы через OpenAI веб-поиск, затем передает в Gemini 3 Pro
        """
        if not self._gemini3_pro:
            await message.reply_text("❌ Gemini 3 Pro недоступен. Проверьте настройки REPLICATE_API_KEY.")
            return

        # Если нужно использовать веб-поиск, сначала собираем материалы
        collected_materials = ""
        if use_web_search:
            if not self._openai:
                await message.reply_text("❌ OpenAI недоступен для веб-поиска. Проверьте настройки OPENAI_API_KEY.")
                return
            
            await message.reply_text("🔍 Собираю материалы из интернета через OpenAI...")
            
            try:
                await message.chat.send_action(action=ChatAction.TYPING)
                
                # Используем OpenAI для сбора материалов
                collected_materials = await self._openai.web_search(query=prompt)
                
                logger.info(f"Собрано материалов через OpenAI веб-поиск: {len(collected_materials)} символов")
                
                # Формируем финальный промпт: исходный запрос + собранные материалы
                final_prompt = f"""{prompt}

---
Собранные материалы из интернета:
{collected_materials}
---

Теперь выполни основной запрос на основе собранных материалов."""
                
            except Exception as exc:
                logger.exception("Ошибка при сборе материалов через OpenAI веб-поиск: {}", exc)
                await message.reply_text(
                    f"⚠️ Не удалось собрать материалы через веб-поиск: {exc}\n\n"
                    "Продолжаю обработку без собранных материалов...",
                    parse_mode=ParseMode.HTML,
                )
                final_prompt = prompt
        else:
            final_prompt = prompt

        await message.reply_text("🤖 Обрабатываю запрос через Gemini 3 Pro...")

        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            
            result = await self._gemini3_pro.generate(
                prompt=final_prompt,
                images=images,
                videos=videos,
                audio=audio,
            )

            # Экранируем HTML-теги в ответе, чтобы избежать ошибок парсинга
            # Заменяем HTML-теги на переносы строк или удаляем их
            escaped_result = result
            # Удаляем или заменяем HTML-теги на переносы строк
            escaped_result = re.sub(r'<br\s*/?>', '\n', escaped_result, flags=re.IGNORECASE)
            escaped_result = re.sub(r'</?p[^>]*>', '\n', escaped_result, flags=re.IGNORECASE)
            escaped_result = re.sub(r'</?div[^>]*>', '\n', escaped_result, flags=re.IGNORECASE)
            # Экранируем оставшиеся HTML-теги
            escaped_result = html.escape(escaped_result)
            # Убираем лишние переносы строк
            escaped_result = re.sub(r'\n{3,}', '\n\n', escaped_result)

            # Формируем полное сообщение с заголовком
            header = "🤖 <b>Gemini 3 Pro</b>\n\n"
            full_message = f"{header}{escaped_result}"
            
            # Telegram лимит: 4096 символов для HTML-сообщений
            # Оставляем запас для заголовка и форматирования
            max_length = 4000
            
            try:
                if len(full_message) > max_length:
                    # Разбиваем на части
                    await message.reply_text(
                        header,
                        parse_mode=ParseMode.HTML,
                    )
                    
                    # Разбиваем текст на части по предложениям/абзацам
                    parts = []
                    current_part = ""
                    
                    # Разбиваем по абзацам (двойной перенос строки)
                    paragraphs = escaped_result.split('\n\n')
                    
                    for para in paragraphs:
                        if len(current_part) + len(para) + 2 > max_length:
                            if current_part:
                                parts.append(current_part.strip())
                            current_part = para
                        else:
                            if current_part:
                                current_part += '\n\n' + para
                            else:
                                current_part = para
                    
                    if current_part:
                        parts.append(current_part.strip())
                    
                    # Отправляем каждую часть
                    for i, part in enumerate(parts, 1):
                        if len(parts) > 1:
                            part = f"<i>(Часть {i}/{len(parts)})</i>\n\n{part}"
                        await message.reply_text(
                            part,
                            parse_mode=ParseMode.HTML,
                        )
                        # Небольшая задержка между частями
                        if i < len(parts):
                            await asyncio.sleep(0.5)
                else:
                    await message.reply_text(
                        full_message,
                        parse_mode=ParseMode.HTML,
                    )
                
                await self._history.add_message(str(chat_id), "assistant", result)
                
            except NetworkError as network_exc:
                logger.exception("Network error while sending Gemini 3 Pro response: {}", network_exc)
                # Пробуем отправить упрощенное сообщение
                try:
                    await message.reply_text(
                        f"🤖 <b>Gemini 3 Pro</b>\n\n"
                        f"✅ Генерация завершена, но возникла проблема с отправкой полного ответа.\n\n"
                        f"Попробуйте запросить ответ еще раз или сократить запрос.",
                        parse_mode=ParseMode.HTML,
                    )
                except Exception:
                    logger.exception("Failed to send error message")
            except Exception as send_exc:
                logger.exception("Error sending Gemini 3 Pro response: {}", send_exc)
                # Пробуем отправить упрощенное сообщение
                try:
                    await message.reply_text(
                        f"🤖 <b>Gemini 3 Pro</b>\n\n"
                        f"✅ Генерация завершена, но возникла ошибка при отправке ответа: {send_exc}",
                        parse_mode=ParseMode.HTML,
                    )
                except Exception:
                    logger.exception("Failed to send error message")

        except Gemini3ProTimeoutError as e:
            await message.reply_text(
                f"⏳ Генерация Gemini 3 Pro заняла слишком много времени. Prediction ID: <code>{e.prediction_id}</code>\n"
                "Попробуйте позже или с другим промптом.",
                parse_mode=ParseMode.HTML,
            )
        except RuntimeError as exc:
            error_msg = str(exc)
            logger.exception("Gemini 3 Pro failed: {}", exc)
            # Если ошибка уже содержит подробное описание, показываем его
            if "Возможные причины:" in error_msg:
                await message.reply_text(
                    f"❌ <b>Ошибка Gemini 3 Pro</b>\n\n{error_msg}",
                    parse_mode=ParseMode.HTML,
                )
            else:
                await message.reply_text(
                    f"❌ Не удалось обработать запрос через Gemini 3 Pro:\n\n{error_msg}",
                    parse_mode=ParseMode.HTML,
                )
        except Exception as exc:
            logger.exception("Gemini 3 Pro failed: {}", exc)
            await message.reply_text(
                f"❌ Не удалось обработать запрос через Gemini 3 Pro: {exc}",
                parse_mode=ParseMode.HTML,
            )

    async def _handle_grok_upscale(
        self,
        chat_id: int,
        message,
        task_id: str,
    ) -> None:
        """Обрабатывает запрос на увеличение разрешения изображения через Grok Upscale."""
        if not self._grok_kie:
            await message.reply_text("❌ Grok Imagine API недоступен. Проверьте настройки.")
            return

        await message.reply_text("🖼️ Увеличиваю разрешение изображения Grok Imagine...")

        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_PHOTO)

            upscale_task_id = await self._grok_kie.upscale_image(task_id)
            await message.reply_text(
                f"✅ Задача на апскейл изображения Grok Imagine создана. Task ID: <code>{upscale_task_id}</code>\nОжидайте, это может занять до 5 минут.",
                parse_mode=ParseMode.HTML,
            )

            image_url = await self._grok_kie.wait_for_result(upscale_task_id)

            if image_url:
                await message.reply_photo(
                    photo=image_url,
                    caption=f"🖼️ Увеличенное изображение Grok Imagine\nTask ID: <code>{upscale_task_id}</code>",
                    parse_mode=ParseMode.HTML,
                )
                await self._history.add_message(str(chat_id), "assistant", f"[grok_upscale] {image_url}")
            else:
                await message.reply_text("❌ Не удалось получить URL увеличенного изображения Grok Imagine.")

        except GrokTimeoutError as e:
            await message.reply_text(
                f"❌ Апскейл изображения Grok Imagine занял слишком много времени. Task ID: <code>{e.task_id}</code>\n"
                "Попробуйте позже.",
                parse_mode=ParseMode.HTML,
            )
        except Exception as exc:
            logger.exception("Grok Imagine upscale failed: {}", exc)
            await message.reply_text(f"❌ Не удалось увеличить разрешение изображения Grok Imagine: {exc}")

    async def _handle_kling_text(
        self,
        chat_id: int,
        message,
        prompt: str,
    ) -> None:
        if not self._kling:
            await message.reply_text("❌ Kling недоступен. Проверьте настройки KIE_API_KEY.")
            return
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._kling.create_text_to_video_task(prompt=prompt)
            await message.reply_text(f"🎬 Kling запущен. Task ID: <code>{task_id}</code>", parse_mode=ParseMode.HTML)
            video_url = await self._kling.wait_for_result(task_id)
            await message.reply_video(video_url, caption="Готово (Kling 2.5)")
            await self._history.add_message(str(chat_id), "assistant", f"[kling_text] {video_url}")
        except KlingTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Kling. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Kling text-to-video failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать видео Kling: {exc}")

    async def _handle_kling_image(
        self,
        chat_id: int,
        message,
        prompt: str,
        image_url: str,
        context: ContextTypes.DEFAULT_TYPE | None = None,
    ) -> None:
        if not self._kling:
            await message.reply_text("❌ Kling недоступен. Проверьте настройки KIE_API_KEY.")
            return
        
        # Получаем длительность из chat_data, если она была выбрана
        duration = "5"  # По умолчанию 5 секунд
        if context and "kling_image_params" in context.chat_data:
            duration = context.chat_data["kling_image_params"].get("duration", "5")
        
        await message.chat.send_action(action=ChatAction.TYPING)
        video_sent = False
        try:
            task_id = await self._kling.create_image_to_video_task(
                prompt=prompt,
                image_url=image_url,
                duration=duration,
            )
            await message.reply_text(f"🖼️ Kling Image-to-Video запущен. Task ID: <code>{task_id}</code>", parse_mode=ParseMode.HTML)
            video_url = await self._kling.wait_for_result(task_id)
            await message.reply_video(video_url, caption="Готово (Kling 2.5 Image-to-Video)")
            video_sent = True
            # Добавляем в историю, но не критично, если не получится
            try:
                await self._history.add_message(str(chat_id), "assistant", f"[kling_image] {video_url}")
            except Exception as history_exc:
                logger.warning("Не удалось добавить в историю, но видео отправлено: {}", history_exc)
        except KlingTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Kling. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except TimeoutError as e:
            # Обрабатываем таймауты от httpx или других источников
            if video_sent:
                logger.warning("Таймаут после успешной отправки видео Kling: {}", e)
            else:
                logger.exception("Kling image-to-video timeout: {}", e)
                await message.reply_text(f"⏳ Таймаут при генерации видео Kling: {e}")
        except Exception as exc:  # noqa: BLE001
            # Если видео уже было отправлено, не показываем ошибку пользователю
            if video_sent:
                logger.warning("Ошибка после успешной отправки видео Kling: {}", exc)
            else:
                # Проверяем, не является ли это таймаутом по тексту
                error_str = str(exc).lower()
                if "timeout" in error_str or "timed out" in error_str:
                    logger.warning("Обнаружен таймаут в тексте ошибки: {}", exc)
                    await message.reply_text(f"⏳ Таймаут при генерации видео Kling")
                else:
                    logger.exception("Kling image-to-video failed: {}", exc)
                    await message.reply_text(f"❌ Не удалось сгенерировать видео Kling: {exc}")

    async def _handle_hailuo_image(
        self,
        chat_id: int,
        message,
        prompt: str,
        image_url: str,
        model: str,
    ) -> None:
        if not self._hailuo:
            await message.reply_text("❌ Hailuo 2.3 недоступен. Проверьте настройки KIE_API_KEY.")
            return
        await message.chat.send_action(action=ChatAction.TYPING)
        try:
            task_id = await self._hailuo.create_image_to_video_task(
                prompt=prompt, image_url=image_url, model=model
            )
            await message.reply_text(f"🖼️ Hailuo 2.3 запущен. Task ID: <code>{task_id}</code>", parse_mode=ParseMode.HTML)
            video_url = await self._hailuo.wait_for_result(task_id)
            await message.reply_video(video_url, caption="Готово (Hailuo 2.3 Image-to-Video)")
            await self._history.add_message(str(chat_id), "assistant", f"[hailuo_image] {video_url}")
        except HailuoTimeoutError as e:
            await message.reply_text(f"⏳ Таймаут ожидания результата Hailuo. Task ID: <code>{e.task_id}</code>", parse_mode=ParseMode.HTML)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Hailuo image-to-video failed: {}", exc)
            await message.reply_text(f"❌ Не удалось сгенерировать видео Hailuo: {exc}")
    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        chat = update.effective_chat
        if not message or not chat:
            return

        user_message_raw = await self._resolve_message_text(message, context)
        user_message = user_message_raw.strip()
        cleaned_text, urls_from_text = self._split_text_and_links(user_message)

        if await self._handle_menu_commands(message, user_message, context):
            return

        mode = context.chat_data.get("image_mode")
        video_mode = context.chat_data.get("video_mode")
        gemini_mode = context.chat_data.get("gemini_mode")
        yandex_mode = context.chat_data.get("yandex_mode")
        search_mode = context.chat_data.get("search_mode", False)
        ideogram_mode = context.chat_data.get("ideogram_mode")
        current_model = context.chat_data.get("image_model", "nano-banana")
        current_video_model = context.chat_data.get("video_model")
        prompt_mode = context.chat_data.get("prompt_mode")
        
        # Обработка режимов Ideogram (должна быть первой, чтобы не перехватывалась другими обработчиками)
        if ideogram_mode:
            params = context.chat_data.get("ideogram_params", {})
            step = params.get("step", "prompt")
            
            if ideogram_mode == "ideogram_text_to_image":
                if step == "prompt":
                    # Ожидаем промпт
                    if not user_message or not user_message.strip():
                        await message.reply_text("Напишите промпт, какое изображение хотите получить.")
                        return
                    params["prompt"] = user_message
                    params["step"] = "style"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("AUTO", callback_data="ideogram_style:AUTO")],
                        [InlineKeyboardButton("GENERAL", callback_data="ideogram_style:GENERAL")],
                        [InlineKeyboardButton("REALISTIC", callback_data="ideogram_style:REALISTIC")],
                        [InlineKeyboardButton("DESIGN", callback_data="ideogram_style:DESIGN")],
                    ])
                    await message.reply_text("Выберите стиль", reply_markup=keyboard)
                    return
                elif step == "negative_prompt":
                    # Получаем negative prompt
                    if not user_message or not user_message.strip():
                        await message.reply_text("Напишите, чего не должно быть на изображении.")
                        return
                    params["negative_prompt"] = user_message
                    context.chat_data["ideogram_params"] = params
                    await self._start_ideogram_text_to_image_generation(chat.id, message, params, context)
                    return
                else:
                    # На других шагах ждем callback'и
                    await message.reply_text("Пожалуйста, используйте кнопки для выбора параметров.")
                    return
            
            elif ideogram_mode == "ideogram_remix":
                # Редактирование (remix)
                if step == "prompt":
                    # Ожидаем промпт (изображение уже есть в params)
                    if not user_message or not user_message.strip():
                        await message.reply_text("Напишите промпт, какое изображение хотите получить.")
                        return
                    params["prompt"] = user_message
                    params["step"] = "num_images"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("1", callback_data="ideogram_remix_num:1"),
                         InlineKeyboardButton("2", callback_data="ideogram_remix_num:2")],
                        [InlineKeyboardButton("3", callback_data="ideogram_remix_num:3"),
                         InlineKeyboardButton("4", callback_data="ideogram_remix_num:4")],
                    ])
                    await message.reply_text("Выберите количество изображений", reply_markup=keyboard)
                    return
                elif step == "waiting_image":
                    # Ожидаем изображение и промпт
                    # Проверяем, что уже есть в params
                    existing_image = params.get("image_url")
                    existing_prompt = params.get("prompt")
                    
                    # Получаем изображение из текущего сообщения, если есть
                    telegram_urls = []
                    if message.photo or getattr(message, "document", None):
                        telegram_urls = await self._extract_image_urls(message, context)
                    
                    # Обновляем изображение, если оно есть в сообщении
                    if telegram_urls:
                        params["image_url"] = telegram_urls[0]
                        existing_image = telegram_urls[0]
                    
                    # Обновляем промпт, если он есть в сообщении
                    if user_message and user_message.strip():
                        params["prompt"] = user_message
                        existing_prompt = user_message
                    
                    # Проверяем, что есть и изображение, и промпт
                    if not existing_image:
                        if not existing_prompt:
                            await message.reply_text("Загрузите ваше изображение и напишите промпт, как вы хотите его изменить.")
                        else:
                            await message.reply_text("Теперь загрузите изображение.")
                        context.chat_data["ideogram_params"] = params
                        return
                    
                    if not existing_prompt:
                        await message.reply_text("Теперь напишите промпт, как вы хотите изменить изображение.")
                        context.chat_data["ideogram_params"] = params
                        return
                    
                    # Есть и изображение, и промпт - переходим к следующему шагу
                    params["step"] = "num_images"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("1", callback_data="ideogram_remix_num:1"),
                         InlineKeyboardButton("2", callback_data="ideogram_remix_num:2")],
                        [InlineKeyboardButton("3", callback_data="ideogram_remix_num:3"),
                         InlineKeyboardButton("4", callback_data="ideogram_remix_num:4")],
                    ])
                    await message.reply_text("Выберите количество изображений", reply_markup=keyboard)
                    return
                else:
                    await message.reply_text("Пожалуйста, используйте кнопки для выбора параметров.")
                    return
            
            elif ideogram_mode == "ideogram_character":
                # Создать AI-персонаж
                if step == "waiting_image_prompt":
                    # Ожидаем изображение и промпт
                    # Проверяем, что уже есть в params
                    existing_image = params.get("reference_image_url")
                    existing_prompt = params.get("prompt")
                    
                    # Получаем изображение из текущего сообщения, если есть
                    telegram_urls = []
                    if message.photo or getattr(message, "document", None):
                        telegram_urls = await self._extract_image_urls(message, context)
                    
                    # Обновляем изображение, если оно есть в сообщении
                    if telegram_urls:
                        params["reference_image_url"] = telegram_urls[0]
                        existing_image = telegram_urls[0]
                    
                    # Обновляем промпт, если он есть в сообщении
                    if user_message and user_message.strip():
                        params["prompt"] = user_message
                        existing_prompt = user_message
                    
                    # Проверяем, что есть и изображение, и промпт
                    if not existing_image:
                        if not existing_prompt:
                            await message.reply_text("Загрузите изображение человека, для которого хотите создать AI-персонаж. Опишите изображение, которое хотите получить со своим AI-персонажем.")
                        else:
                            await message.reply_text("Теперь загрузите изображение человека.")
                        context.chat_data["ideogram_params"] = params
                        return
                    
                    if not existing_prompt:
                        await message.reply_text("Теперь опишите изображение, которое хотите получить со своим AI-персонажем.")
                        context.chat_data["ideogram_params"] = params
                        return
                    
                    # Есть и изображение, и промпт - переходим к следующему шагу
                    params["step"] = "style"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("AUTO", callback_data="ideogram_char_style:AUTO")],
                        [InlineKeyboardButton("REALISTIC", callback_data="ideogram_char_style:REALISTIC")],
                        [InlineKeyboardButton("FICTION", callback_data="ideogram_char_style:FICTION")],
                    ])
                    await message.reply_text("Выберите стиль", reply_markup=keyboard)
                    return
                elif step == "negative_prompt":
                    # Получаем negative prompt
                    if not user_message or not user_message.strip():
                        await message.reply_text("Напишите, чего не должно быть на изображении.")
                        return
                    params["negative_prompt"] = user_message
                    context.chat_data["ideogram_params"] = params
                    await self._start_ideogram_character_generation(chat.id, message, params, context)
                    return
                else:
                    await message.reply_text("Пожалуйста, используйте кнопки для выбора параметров.")
                    return
            
            elif ideogram_mode == "ideogram_character_edit":
                # Изменить AI-персонаж
                if step == "waiting_character_image":
                    # Ожидаем изображение AI-персонажа
                    telegram_urls = await self._extract_image_urls(message, context)
                    if not telegram_urls:
                        await message.reply_text("Загрузите вашего AI-персонажа")
                        return
                    params["character_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_reference_image"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Загрузите референсное изображение для изменения AI-персонажа")
                    return
                elif step == "waiting_reference_image":
                    # Ожидаем референсное изображение
                    telegram_urls = await self._extract_image_urls(message, context)
                    if not telegram_urls:
                        await message.reply_text("Загрузите референсное изображение для изменения AI-персонажа")
                        return
                    params["reference_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_prompt"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Опишите итоговое изображение, которое хотите получить.")
                    return
                elif step == "waiting_prompt":
                    # Ожидаем промпт
                    if not user_message or not user_message.strip():
                        await message.reply_text("Опишите итоговое изображение, которое хотите получить.")
                        return
                    params["prompt"] = user_message
                    params["step"] = "num_images"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("1", callback_data="ideogram_char_edit_num:1"),
                         InlineKeyboardButton("2", callback_data="ideogram_char_edit_num:2")],
                        [InlineKeyboardButton("3", callback_data="ideogram_char_edit_num:3"),
                         InlineKeyboardButton("4", callback_data="ideogram_char_edit_num:4")],
                    ])
                    await message.reply_text("Выберите количество изображений", reply_markup=keyboard)
                    return
                elif step == "prompt":
                    # Если пользователь только что сгенерировал персонажа и решил его отредактировать
                    if not user_message or not user_message.strip():
                        await message.reply_text("Напишите промпт, какое изображение с вашим AI-персонажем хотите получить.")
                        return
                    params["prompt"] = user_message
                    params["step"] = "num_images"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("1", callback_data="ideogram_char_edit_num:1"),
                         InlineKeyboardButton("2", callback_data="ideogram_char_edit_num:2")],
                        [InlineKeyboardButton("3", callback_data="ideogram_char_edit_num:3"),
                         InlineKeyboardButton("4", callback_data="ideogram_char_edit_num:4")],
                    ])
                    await message.reply_text("Выберите количество изображений", reply_markup=keyboard)
                    return
                else:
                    await message.reply_text("Пожалуйста, используйте кнопки для выбора параметров.")
                    return
            
            elif ideogram_mode == "ideogram_character_remix":
                # Ремикс AI-персонажа
                if step == "prompt":
                    # Если пользователь только что сгенерировал персонажа и решил его отредактировать
                    if not user_message or not user_message.strip():
                        await message.reply_text("Напишите промпт, какое изображение с вашим AI-персонажем хотите получить.")
                        return
                    params["prompt"] = user_message
                    params["step"] = "num_images"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("1", callback_data="ideogram_char_remix_num:1"),
                         InlineKeyboardButton("2", callback_data="ideogram_char_remix_num:2")],
                        [InlineKeyboardButton("3", callback_data="ideogram_char_remix_num:3"),
                         InlineKeyboardButton("4", callback_data="ideogram_char_remix_num:4")],
                    ])
                    await message.reply_text("Выберите количество изображений", reply_markup=keyboard)
                    return
                elif step == "waiting_character_image":
                    # Ожидаем изображение AI-персонажа
                    telegram_urls = await self._extract_image_urls(message, context)
                    if not telegram_urls:
                        await message.reply_text("Загрузите вашего AI-персонажа")
                        return
                    params["character_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_reference_image"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Загрузите референсное изображение для изменения AI-персонажа")
                    return
                elif step == "waiting_reference_image":
                    # Ожидаем референсное изображение
                    telegram_urls = await self._extract_image_urls(message, context)
                    if not telegram_urls:
                        await message.reply_text("Загрузите референсное изображение для изменения AI-персонажа")
                        return
                    params["reference_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_prompt"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Опишите итоговое изображение, которое хотите получить.")
                    return
                elif step == "waiting_prompt":
                    # Ожидаем промпт
                    if not user_message or not user_message.strip():
                        await message.reply_text("Опишите итоговое изображение, которое хотите получить.")
                        return
                    params["prompt"] = user_message
                    params["step"] = "num_images"
                    context.chat_data["ideogram_params"] = params
                    
                    keyboard = InlineKeyboardMarkup([
                        [InlineKeyboardButton("1", callback_data="ideogram_char_remix_num:1"),
                         InlineKeyboardButton("2", callback_data="ideogram_char_remix_num:2")],
                        [InlineKeyboardButton("3", callback_data="ideogram_char_remix_num:3"),
                         InlineKeyboardButton("4", callback_data="ideogram_char_remix_num:4")],
                    ])
                    await message.reply_text("Выберите количество изображений", reply_markup=keyboard)
                    return
                else:
                    await message.reply_text("Пожалуйста, используйте кнопки для выбора параметров.")
                    return

        # Обработка изображений в режимах Ideogram (должна быть перед другими обработчиками изображений)
        if ideogram_mode:
            params = context.chat_data.get("ideogram_params", {})
            step = params.get("step", "")
            
            # Проверяем, есть ли изображение в сообщении
            telegram_urls = []
            if message.photo or getattr(message, "document", None):
                telegram_urls = await self._extract_image_urls(message, context)
            
            # Обработка изображений для ideogram_remix уже происходит в блоке выше (для текстовых сообщений)
            # Здесь обрабатываем только случаи, когда приходит только изображение без текста
            if ideogram_mode == "ideogram_remix" and step == "waiting_image":
                # Проверяем, что уже есть в params
                existing_image = params.get("image_url")
                existing_prompt = params.get("prompt")
                
                # Если есть только изображение в сообщении, но нет текста
                if telegram_urls and not user_message:
                    params["image_url"] = telegram_urls[0]
                    context.chat_data["ideogram_params"] = params
                    if not existing_prompt:
                        await message.reply_text("Теперь напишите промпт, как вы хотите изменить изображение.")
                    return
                # Если есть и изображение, и промпт уже в params - не обрабатываем здесь, обработается в блоке выше
                if existing_image and existing_prompt:
                    return
            
            # Обработка изображений для ideogram_character уже происходит в блоке выше
            # Здесь обрабатываем только случаи, когда приходит только изображение без текста
            elif ideogram_mode == "ideogram_character" and step == "waiting_image_prompt":
                # Проверяем, что уже есть в params
                existing_image = params.get("reference_image_url")
                existing_prompt = params.get("prompt")
                
                # Если есть только изображение в сообщении, но нет текста
                if telegram_urls and not user_message:
                    params["reference_image_url"] = telegram_urls[0]
                    context.chat_data["ideogram_params"] = params
                    if not existing_prompt:
                        await message.reply_text("Теперь опишите изображение, которое хотите получить со своим AI-персонажем.")
                    return
                # Если есть и изображение, и промпт уже в params - не обрабатываем здесь, обработается в блоке выше
                if existing_image and existing_prompt:
                    return
            
            elif ideogram_mode == "ideogram_character_edit":
                if step == "waiting_character_image" and telegram_urls:
                    params["character_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_reference_image"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Загрузите референсное изображение для изменения AI-персонажа")
                    return
                elif step == "waiting_reference_image" and telegram_urls:
                    params["reference_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_prompt"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Опишите итоговое изображение, которое хотите получить.")
                    return
            
            elif ideogram_mode == "ideogram_character_remix":
                if step == "waiting_character_image" and telegram_urls:
                    params["character_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_reference_image"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Загрузите референсное изображение для изменения AI-персонажа")
                    return
                elif step == "waiting_reference_image" and telegram_urls:
                    params["reference_image_url"] = telegram_urls[0]
                    params["step"] = "waiting_prompt"
                    context.chat_data["ideogram_params"] = params
                    await message.reply_text("Опишите итоговое изображение, которое хотите получить.")
                    return

        # Обработка Nana Banana Pro (проверяем ПЕРЕД Gemini 3 Pro, чтобы запросы шли в правильное место)
        if mode == "nana_banana_pro":
            # Одиночное изображение или только текст
            telegram_urls: list[str] = []
            if message.photo or getattr(message, "document", None):
                telegram_urls = await self._extract_image_urls(message, context)
            
            # Проверяем, есть ли сохраненные изображения из предыдущих сообщений
            pending_images = context.chat_data.get("nana_banana_pro_pending_images", [])
            image_sources = urls_from_text + telegram_urls + pending_images
            
            description = cleaned_text or user_message
            
            # Если есть изображения, но нет текста - сохраняем изображения
            if image_sources and not description:
                if "nana_banana_pro_pending_images" not in context.chat_data:
                    context.chat_data["nana_banana_pro_pending_images"] = []
                new_images = (urls_from_text + telegram_urls)[:8]
                context.chat_data["nana_banana_pro_pending_images"].extend(new_images)
                # Ограничиваем до 8 изображений
                context.chat_data["nana_banana_pro_pending_images"] = context.chat_data["nana_banana_pro_pending_images"][:8]
                await message.reply_text("Изображения получены. Теперь отправь текстовое описание (промпт) для генерации.")
                return

            # Если нет текста и нет изображений - просим описать
            if not description:
                await message.reply_text("Пожалуйста, опиши, что нужно нарисовать.")
                return

            image_request = detect_image_request(description, force=True)
            if not image_request:
                await message.reply_text("Добавь чуть больше деталей или уточни стиль/формат.")
                return

            image_request.prompt = description
            # Если есть изображения, используем их как референс (до 8 изображений)
            if image_sources:
                image_request.image_urls = image_sources[:8]
            
            await self._history.add_message(str(chat.id), "user", user_message)
            await self._handle_image_request(chat.id, message, image_request, model=current_model, context=context)
            # Очищаем сохраненные изображения после использования
            context.chat_data.pop("nana_banana_pro_pending_images", None)
            return

        # Обработка Gemini 3 Pro
        if gemini_mode == "gemini3_pro":
            if not self._gemini3_pro:
                await message.reply_text("❌ Gemini 3 Pro недоступен. Проверьте настройки REPLICATE_API_KEY.")
                return
            
            # Обрабатываем медиа (изображения, видео, аудио)
            media_group_id = getattr(message, "media_group_id", None)
            
            # Если это медиагруппа, аккумулируем медиа
            if media_group_id:
                if "media_group_data" not in context.chat_data:
                    context.chat_data["media_group_data"] = {}
                if media_group_id not in context.chat_data["media_group_data"]:
                    context.chat_data["media_group_data"][media_group_id] = {
                        "images": [], "videos": [], "audio": None, "text": "", "processed": False
                    }
                
                group_data = context.chat_data["media_group_data"][media_group_id]
                
                # Извлекаем и сохраняем URL изображений
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                    group_data["images"].extend(telegram_urls)
                
                # Извлекаем и сохраняем URL видео
                if getattr(message, "video", None):
                    video_file = await context.bot.get_file(message.video.file_id)
                    video_url = f"https://api.telegram.org/file/bot{settings.telegram_token}/{video_file.file_path}"
                    group_data["videos"].append(video_url)
                
                # Извлекаем и сохраняем URL аудио
                if getattr(message, "audio", None) or getattr(message, "voice", None):
                    audio_file = await context.bot.get_file((message.audio or message.voice).file_id)
                    audio_url = f"https://api.telegram.org/file/bot{settings.telegram_token}/{audio_file.file_path}"
                    group_data["audio"] = audio_url
                
                # Сохраняем текст из подписи
                if user_message and not group_data["text"]:
                    group_data["text"] = user_message
                
                # Пропускаем, если уже обрабатывается
                if group_data["processed"]:
                    return
                
                # Помечаем как обрабатываемое
                group_data["processed"] = True
                
                # Ждем немного, чтобы накопились другие сообщения в группе
                await asyncio.sleep(0.5)
                
                # Проверяем накопленные данные
                accumulated_images = group_data["images"]
                accumulated_videos = group_data["videos"]
                accumulated_audio = group_data["audio"]
                stored_text = group_data["text"]
                
                # Если есть медиа, но нет текста - сохраняем медиа для последующего использования
                if (accumulated_images or accumulated_videos or accumulated_audio) and not stored_text:
                    if "gemini3_pro_pending_images" not in context.chat_data:
                        context.chat_data["gemini3_pro_pending_images"] = []
                    if "gemini3_pro_pending_videos" not in context.chat_data:
                        context.chat_data["gemini3_pro_pending_videos"] = []
                    context.chat_data["gemini3_pro_pending_images"].extend(accumulated_images[:10])
                    context.chat_data["gemini3_pro_pending_videos"].extend(accumulated_videos[:10])
                    if accumulated_audio:
                        context.chat_data["gemini3_pro_pending_audio"] = accumulated_audio
                    await message.reply_text("Медиа получены. Теперь отправь текстовый запрос (промпт) для обработки.")
                    return
                
                # Обрабатываем, если есть текст
                if stored_text:
                    # Определяем, нужен ли веб-поиск
                    search_keywords = [
                        "найди", "найти", "собери", "собрать", "информация о", "информацию о",
                        "материалы о", "материалы по", "что такое", "кто такой", "когда",
                        "где", "как работает", "последние новости", "актуальная информация",
                        "исследование", "анализ", "сравни", "сравнение", "обзор"
                    ]
                    use_web_search = any(keyword in stored_text.lower() for keyword in search_keywords)
                    if context.chat_data.get("gemini3_pro_use_web_search", False):
                        use_web_search = True
                    
                    # stored_text уже содержит URL, так как это user_message
                    await self._handle_gemini3_pro_request(
                        chat.id, message, stored_text,
                        images=accumulated_images[:10] if accumulated_images else None,
                        videos=accumulated_videos[:10] if accumulated_videos else None,
                        audio=accumulated_audio if accumulated_audio else None,
                        use_web_search=use_web_search,
                    )
                    # Очищаем сохраненные медиа после использования
                    context.chat_data.pop("gemini3_pro_pending_images", None)
                    context.chat_data.pop("gemini3_pro_pending_videos", None)
                    context.chat_data.pop("gemini3_pro_pending_audio", None)
                return
            
            # Одиночное медиа или только текст
            telegram_images: list[str] = []
            telegram_videos: list[str] = []
            telegram_audio: str | None = None
            
            if message.photo or getattr(message, "document", None):
                telegram_images = await self._extract_image_urls(message, context)
            
            if getattr(message, "video", None):
                video_file = await context.bot.get_file(message.video.file_id)
                telegram_videos = [f"https://api.telegram.org/file/bot{settings.telegram_token}/{video_file.file_path}"]
            
            if getattr(message, "audio", None) or getattr(message, "voice", None):
                audio_file = await context.bot.get_file((message.audio or message.voice).file_id)
                telegram_audio = f"https://api.telegram.org/file/bot{settings.telegram_token}/{audio_file.file_path}"
            
            # Разделяем URL из текста на медиафайлы и веб-страницы
            media_urls, web_page_urls = self._separate_media_and_web_urls(urls_from_text)
            
            # Проверяем, есть ли сохраненные медиа из предыдущих сообщений
            pending_images = context.chat_data.get("gemini3_pro_pending_images", [])
            pending_videos = context.chat_data.get("gemini3_pro_pending_videos", [])
            pending_audio = context.chat_data.get("gemini3_pro_pending_audio")
            
            # Используем только медиафайлы для images/videos/audio
            all_images = (media_urls.get("images", []) + telegram_images + pending_images)[:10]
            all_videos = (media_urls.get("videos", []) + telegram_videos + pending_videos)[:10]
            all_audio = media_urls.get("audio") or telegram_audio or pending_audio
            
            # Формируем промпт: добавляем веб-страницы обратно, чтобы они были обработаны в generate()
            # Используем user_message (с URL), а не cleaned_text (без URL)
            description = user_message if user_message else cleaned_text
            # Если есть веб-страницы, но их нет в description, добавляем их
            if web_page_urls and not any(url in description for url in web_page_urls):
                description = f"{description} {' '.join(web_page_urls)}"
            
            # Если есть медиа, но нет текста - сохраняем медиа
            if (all_images or all_videos or all_audio) and not description:
                if "gemini3_pro_pending_images" not in context.chat_data:
                    context.chat_data["gemini3_pro_pending_images"] = []
                if "gemini3_pro_pending_videos" not in context.chat_data:
                    context.chat_data["gemini3_pro_pending_videos"] = []
                # Разделяем URL на медиафайлы и веб-страницы
                media_urls, _ = self._separate_media_and_web_urls(urls_from_text)
                new_images = (media_urls.get("images", []) + telegram_images)[:10]
                new_videos = telegram_videos[:10]
                context.chat_data["gemini3_pro_pending_images"].extend(new_images)
                context.chat_data["gemini3_pro_pending_videos"].extend(new_videos)
                # Ограничиваем до 10 изображений и 10 видео
                context.chat_data["gemini3_pro_pending_images"] = context.chat_data["gemini3_pro_pending_images"][:10]
                context.chat_data["gemini3_pro_pending_videos"] = context.chat_data["gemini3_pro_pending_videos"][:10]
                if telegram_audio:
                    context.chat_data["gemini3_pro_pending_audio"] = telegram_audio
                await message.reply_text("Медиа получены. Теперь отправь текстовый запрос (промпт) для обработки.")
                return
            
            # Если нет текста и нет медиа - просим отправить запрос
            if not description:
                await message.reply_text("Пожалуйста, отправь текстовый запрос (промпт) для Gemini 3 Pro.")
                return
            
            # Определяем, нужен ли веб-поиск для сбора материалов
            # Проверяем ключевые слова, которые указывают на необходимость поиска информации
            search_keywords = [
                "найди", "найти", "собери", "собрать", "информация о", "информацию о",
                "материалы о", "материалы по", "что такое", "кто такой", "когда",
                "где", "как работает", "последние новости", "актуальная информация",
                "исследование", "анализ", "сравни", "сравнение", "обзор"
            ]
            use_web_search = any(keyword in description.lower() for keyword in search_keywords)
            
            # Также проверяем явный флаг в контексте
            if context.chat_data.get("gemini3_pro_use_web_search", False):
                use_web_search = True
            
            # Обрабатываем запрос
            await self._handle_gemini3_pro_request(
                chat.id, message, description,
                images=all_images if all_images else None,
                videos=all_videos if all_videos else None,
                audio=all_audio if all_audio else None,
                use_web_search=use_web_search,
            )
            # Очищаем сохраненные медиа после использования
            context.chat_data.pop("gemini3_pro_pending_images", None)
            context.chat_data.pop("gemini3_pro_pending_videos", None)
            context.chat_data.pop("gemini3_pro_pending_audio", None)
            return

        # Обработка Yandex GPT
        if yandex_mode == "yandex_gpt":
            if not self._yandex_gpt:
                await message.reply_text("❌ Yandex GPT недоступен. Проверьте настройки YANDEX_API_KEY и YANDEX_FOLDER_ID.")
                return
            
            # Если нет текста - просим отправить запрос
            if not user_message:
                await message.reply_text("Пожалуйста, отправьте текстовый запрос для Yandex GPT.")
                return
            
            # Обрабатываем запрос
            await self._handle_yandex_gpt_request(chat.id, message, user_message)
            return

        # Обработка Flux Kontext Pro (редактирование изображений)
        if mode == "flux_kontext":
            media_group_id = getattr(message, "media_group_id", None)
            
            # If part of media group, accumulate images
            if media_group_id:
                if "media_group_data" not in context.chat_data:
                    context.chat_data["media_group_data"] = {}
                if media_group_id not in context.chat_data["media_group_data"]:
                    context.chat_data["media_group_data"][media_group_id] = {"urls": [], "text": "", "processed": False}
                
                group_data = context.chat_data["media_group_data"][media_group_id]
                
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                    group_data["urls"].extend(telegram_urls)
                
                if user_message and not group_data["text"]:
                    group_data["text"] = user_message
                
                if group_data["processed"]:
                    return
                
                group_data["processed"] = True
                await asyncio.sleep(0.5)
                
                accumulated_urls = group_data["urls"]
                stored_text = group_data["text"]
                
                if accumulated_urls:
                    image_url = accumulated_urls[0]  # Используем первое изображение
                    description = cleaned_text if cleaned_text else (stored_text or "")
                    # Проверяем наличие промпта
                    if not description or not description.strip():
                        await message.reply_text(
                            "⚠️ <b>Требуется описание</b>\n\n"
                            "Пожалуйста, опишите, что нужно изменить в изображении.",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    # Не сбрасываем режим, чтобы пользователь мог продолжить редактирование
                    await self._history.add_message(str(chat.id), "user", description)
                    await self._handle_flux_kontext_edit(chat.id, message, image_url, description)
                return
            
            # Single image
            telegram_urls: list[str] = []
            if message.photo or getattr(message, "document", None):
                telegram_urls = await self._extract_image_urls(message, context)
            
            image_sources = urls_from_text + telegram_urls
            if not image_sources:
                await message.reply_text(
                    "Добавь изображение для редактирования и опиши, что нужно изменить."
                )
                return
            
            description = cleaned_text or user_message
            if not description:
                await message.reply_text("Опиши, что нужно изменить в изображении.")
                return
            
            image_url = image_sources[0]  # Используем первое изображение
            # Не сбрасываем режим, чтобы пользователь мог продолжить редактирование
            await self._history.add_message(str(chat.id), "user", user_message)
            await self._handle_flux_kontext_edit(chat.id, message, image_url, description)
            return

        # Обработка текстовых сообщений для FLUX Iconic Locations (Свой вариант)
        if mode == "flux_iconic_locations":
            # Проверяем, выбрал ли пользователь "Свой вариант"
            params = context.chat_data.get("flux_iconic_locations_params", {})
            custom_location = params.get("custom_location", False)
            
            # Если нет фото в сообщении, но есть текст и выбран "Свой вариант"
            if not message.photo and not getattr(message, "document", None) and user_message and custom_location:
                # Сохраняем текст как локацию
                if "flux_iconic_locations_params" not in context.chat_data:
                    context.chat_data["flux_iconic_locations_params"] = {}
                context.chat_data["flux_iconic_locations_params"]["location"] = user_message
                context.chat_data["flux_iconic_locations_params"]["custom_location"] = False  # Сбрасываем флаг
                
                # Проверяем, есть ли фото
                photo = params.get("photo")
                
                if photo:
                    # Фото есть, можно отправлять запрос
                    keyboard = InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🚀 Отправить", callback_data="flux_iconic_location_generate"),
                            ],
                            [
                                InlineKeyboardButton("🔄 Изменить локацию", callback_data="flux_iconic_location_change_location"),
                            ],
                        ]
                    )
                    await message.reply_text(
                        f"✅ Локация сохранена: <b>{user_message}</b>\n\n"
                        f"📸 Фото: ✓\n"
                        f"📍 Локация: ✓\n\n"
                        f"Все параметры выбраны! Нажмите \"🚀 Отправить\" для обработки.",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                else:
                    # Фото нет, показываем сообщение с просьбой отправить фото
                    keyboard = InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🔄 Изменить локацию", callback_data="flux_iconic_location_change_location"),
                            ],
                        ]
                    )
                    await message.reply_text(
                        f"✅ Локация сохранена: <b>{user_message}</b>\n\n"
                        f"Осталось отправить фото.",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                return

        # Обработка приложений FLUX Kontext apps (одиночное изображение)
        if mode in {
            "flux_change_haircut",
            "flux_portrait_series",
            "flux_iconic_locations",
            "flux_impossible_scenarios",
            "flux_cartoonify",
            "flux_text_removal",
            "flux_restore_image",
        }:
            telegram_urls: list[str] = []
            if message.photo or getattr(message, "document", None):
                telegram_urls = await self._extract_image_urls(message, context)
            urls = urls_from_text + telegram_urls
            if not urls:
                await message.reply_text("Добавь изображение для обработки (можно как файл или фото).")
                return

            image_url = urls[0]
            description = cleaned_text or user_message or ""
            await self._history.add_message(str(chat.id), "user", user_message)

            model_name = ""
            app_title = ""
            if mode == "flux_change_haircut":
                # Сохраняем URL фото в chat_data
                if "flux_haircut_params" not in context.chat_data:
                    context.chat_data["flux_haircut_params"] = {}
                context.chat_data["flux_haircut_params"]["photo"] = image_url
                
                # Проверяем, все ли параметры выбраны
                params = context.chat_data.get("flux_haircut_params", {})
                photo = params.get("photo")
                haircut = params.get("haircut")
                hair_color = params.get("hair_color")
                
                if photo and haircut and hair_color:
                    # Все параметры выбраны, показываем кнопку "Отправить"
                    keyboard = InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🚀 Отправить", callback_data="flux_haircut_generate"),
                            ],
                            [
                                InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset"),
                            ],
                        ]
                    )
                    await message.reply_text(
                        "✅ <b>Все параметры выбраны!</b>\n\n"
                        "📸 Фото: ✓\n"
                        "💇 Прическа: ✓\n"
                        "🎨 Цвет: ✓\n\n"
                        "Нажмите \"🚀 Отправить\" для обработки.",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                else:
                    # Не все параметры выбраны, показываем меню выбора
                    missing = []
                    if not haircut:
                        missing.append("💇 прическу")
                    if not hair_color:
                        missing.append("🎨 цвет волос")
                    
                    buttons = []
                    if not haircut:
                        buttons.append([InlineKeyboardButton("ПРИЧЕСКИ", callback_data="flux_haircut_root")])
                    if not hair_color:
                        buttons.append([InlineKeyboardButton("ЦВЕТ ВОЛОС", callback_data="flux_haircolor_root")])
                    buttons.append([InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset")])
                    
                    keyboard = InlineKeyboardMarkup(buttons) if buttons else None
                    await message.reply_text(
                        "📸 <b>Фото получено!</b>\n\n"
                        f"Осталось выбрать: {', '.join(missing)}",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                return
            elif mode == "flux_portrait_series":
                model_name = "flux-kontext-apps/portrait-series"
                app_title = "FLUX Portrait Series"
                # Проверяем наличие промпта или параметров
                if not description or not description.strip():
                    await message.reply_text(
                        "⚠️ <b>Требуется описание или параметры</b>\n\n"
                        "Пожалуйста, укажите параметры в тексте сообщения или используйте кнопки для выбора.\n\n"
                        "Доступные параметры:\n"
                        "• background: цвет или фон (например, black, white)\n"
                        "• num_images: сколько портретов сгенерировать (1–20)\n"
                        "• aspect_ratio, output_format, safety_tolerance",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            elif mode == "flux_iconic_locations":
                model_name = "flux-kontext-apps/iconic-locations"
                app_title = "FLUX Iconic Locations"
                # Сохраняем URL фото в chat_data
                if "flux_iconic_locations_params" not in context.chat_data:
                    context.chat_data["flux_iconic_locations_params"] = {}
                context.chat_data["flux_iconic_locations_params"]["photo"] = image_url
                
                # Проверяем наличие локации в chat_data или в промпте
                params = context.chat_data.get("flux_iconic_locations_params", {})
                location = params.get("location")
                
                if not location and (not description or not description.strip()):
                    # Локация не выбрана, показываем меню выбора
                    keyboard = InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("Эйфелева башня (Париж)", callback_data="flux_iconic_location_select:Eiffel Tower"),
                            ],
                            [
                                InlineKeyboardButton("Бурдж-Халифа (Дубай)", callback_data="flux_iconic_location_select:Burj Khalifa"),
                            ],
                            [
                                InlineKeyboardButton("Таймс-сквер (Нью-Йорк)", callback_data="flux_iconic_location_select:Times Square"),
                            ],
                            [
                                InlineKeyboardButton("Красная площадь (Москва)", callback_data="flux_iconic_location_select:Red Square"),
                            ],
                            [
                                InlineKeyboardButton("Москва Сити (Москва)", callback_data="flux_iconic_location_select:Moscow City"),
                            ],
                            [
                                InlineKeyboardButton("Перекрёсток Сибуя (Токио)", callback_data="flux_iconic_location_select:Shibuya Crossing"),
                            ],
                            [
                                InlineKeyboardButton("Храм Лемпуянг (Бали)", callback_data="flux_iconic_location_select:Lempuyang Temple"),
                            ],
                            [
                                InlineKeyboardButton("Колизей (Рим)", callback_data="flux_iconic_location_select:Colosseum"),
                            ],
                            [
                                InlineKeyboardButton("Биг-Бен (Лондон)", callback_data="flux_iconic_location_select:Big Ben"),
                            ],
                            [
                                InlineKeyboardButton("Оперный театр (Сидней)", callback_data="flux_iconic_location_select:Sydney Opera House"),
                            ],
                            [
                                InlineKeyboardButton("Свой вариант", callback_data="flux_iconic_location_custom"),
                            ],
                            [
                                InlineKeyboardButton("⬅️ Вернуться в меню", callback_data="flux_iconic_location_back_to_menu"),
                            ],
                        ]
                    )
                    await message.reply_text(
                        "📸 <b>Фото получено!</b>\n\n"
                        "Осталось выбрать локацию:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    return
                
                # Если локация выбрана через кнопки, используем её вместо промпта
                if location:
                    description = location
            elif mode == "flux_impossible_scenarios":
                model_name = "flux-kontext-apps/impossible-scenarios"
                app_title = "FLUX Impossible Scenarios"
                # Проверяем наличие промпта с описанием сцены
                if not description or not description.strip():
                    await message.reply_text(
                        "⚠️ <b>Требуется описание сцены</b>\n\n"
                        "Пожалуйста, опишите сцену в тексте сообщения.\n\n"
                        "Примеры: \"на Марсе\", \"под водой\", \"в космосе\", \"летаю над городом\" и т.д.",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            elif mode == "flux_cartoonify":
                model_name = "flux-kontext-apps/cartoonify"
                app_title = "FLUX Cartoonify"
                # Проверяем наличие промпта или параметров
                if not description or not description.strip():
                    await message.reply_text(
                        "⚠️ <b>Требуется описание или параметры</b>\n\n"
                        "Пожалуйста, укажите параметры в тексте сообщения.\n\n"
                        "Доступные параметры:\n"
                        "• aspect_ratio: соотношение сторон (например, 16:9, 1:1)\n"
                        "• output_format: формат вывода (png, jpeg, webp)",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            elif mode == "flux_text_removal":
                model_name = "flux-kontext-apps/text-removal"
                app_title = "FLUX Text Removal"
                # Text Removal может работать без промпта - это основная функция
                pass
            elif mode == "flux_restore_image":
                model_name = "flux-kontext-apps/restore-image"
                app_title = "FLUX Restore Image"
                # Restore Image может работать без промпта - это основная функция
                pass

            await self._handle_flux_app_single_image(chat.id, message, description, image_url, model_name, app_title, context)
            return

        # Обработка FLUX Multi Image (два изображения)
        if mode == "flux_multi_image":
            media_group_id = getattr(message, "media_group_id", None)

            # Если это альбом (media group) — аккумулируем 2 изображения
            if media_group_id:
                if "media_group_data" not in context.chat_data:
                    context.chat_data["media_group_data"] = {}
                if media_group_id not in context.chat_data["media_group_data"]:
                    context.chat_data["media_group_data"][media_group_id] = {"urls": [], "text": "", "processed": False}

                group_data = context.chat_data["media_group_data"][media_group_id]

                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                    group_data["urls"].extend(telegram_urls)

                if user_message and not group_data["text"]:
                    group_data["text"] = user_message

                if group_data["processed"]:
                    return

                group_data["processed"] = True
                await asyncio.sleep(0.5)

                accumulated_urls = group_data["urls"]
                stored_text = group_data["text"]

                if len(accumulated_urls) >= 2:
                    img1, img2 = accumulated_urls[0], accumulated_urls[1]
                    description = cleaned_text if cleaned_text else (stored_text or "")
                    # Проверяем наличие промпта
                    if not description or not description.strip():
                        await message.reply_text(
                            "⚠️ <b>Требуется описание</b>\n\n"
                            "Пожалуйста, опишите, как объединить два изображения.\n\n"
                            "Примеры: \"создай коллаж\", \"объедини в одну сцену\", \"смешай стили\" и т.д.",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    await self._history.add_message(str(chat.id), "user", description)
                    await self._handle_flux_multi_image(chat.id, message, description, img1, img2)
                else:
                    await message.reply_text("Добавь минимум два изображения в одном альбоме (media group), чтобы объединить их.")
                return

            # Без media group: пробуем взять два изображения/URL из сообщения
            telegram_urls: list[str] = []
            if message.photo or getattr(message, "document", None):
                telegram_urls = await self._extract_image_urls(message, context)
            image_sources = urls_from_text + telegram_urls
            if len(image_sources) < 2:
                await message.reply_text(
                    "Для FLUX Multi Image нужно минимум два изображения.\n"
                    "Отправь альбом с 2 картинками или сообщение с двумя URL изображений."
                )
                return

            img1, img2 = image_sources[0], image_sources[1]
            description = cleaned_text or user_message or ""
            # Проверяем наличие промпта
            if not description or not description.strip():
                await message.reply_text(
                    "⚠️ <b>Требуется описание</b>\n\n"
                    "Пожалуйста, опишите, как объединить два изображения.\n\n"
                    "Примеры: \"создай коллаж\", \"объедини в одну сцену\", \"смешай стили\" и т.д.",
                    parse_mode=ParseMode.HTML,
                )
                return
            await self._history.add_message(str(chat.id), "user", description)
            await self._handle_flux_multi_image(chat.id, message, description, img1, img2)
            return

        # Обработка генерации видео (проверяем раньше, чем изображения)
        if video_mode in {"veo_text", "veo_image", "veo_transition", "veo_reference", "veo_extend", "kling_text", "kling_image", "wan_text", "wan_image", "hailuo_standard", "hailuo_pro", "grok_text_video", "grok_image_video"}:
            # Для image-to-video обрабатываем изображения
            if video_mode == "veo_image":
                media_group_id = getattr(message, "media_group_id", None)
                
                if media_group_id:
                    if "media_group_data" not in context.chat_data:
                        context.chat_data["media_group_data"] = {}
                    if media_group_id not in context.chat_data["media_group_data"]:
                        context.chat_data["media_group_data"][media_group_id] = {"urls": [], "text": "", "processed": False}
                    
                    group_data = context.chat_data["media_group_data"][media_group_id]
                    
                    if message.photo or getattr(message, "document", None):
                        telegram_urls = await self._extract_image_urls(message, context)
                        group_data["urls"].extend(telegram_urls)
                    
                    if user_message and not group_data["text"]:
                        group_data["text"] = user_message
                    
                    if group_data["processed"]:
                        return
                    
                    group_data["processed"] = True
                    await asyncio.sleep(0.5)
                    
                    accumulated_urls = group_data["urls"]
                    stored_text = group_data["text"]
                    
                    if accumulated_urls and stored_text:
                        image_sources = urls_from_text + accumulated_urls
                        description = cleaned_text if cleaned_text else stored_text
                        # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                        await self._history.add_message(str(chat.id), "user", stored_text)
                        await self._handle_video_request(
                            chat.id, message, description, current_video_model, image_urls=image_sources[:2]
                        )
                    return
                
                # Одна картинка
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                
                image_sources = urls_from_text + telegram_urls
                if image_sources:
                    description = cleaned_text or user_message or "Generate video from image"
                    # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                    await self._history.add_message(str(chat.id), "user", user_message or "Generate video")
                    await self._handle_video_request(
                        chat.id, message, description, current_video_model, image_urls=image_sources[:2]
                    )
                    return
                else:
                    await message.reply_text("Пожалуйста, добавь изображение для генерации видео.")
                    return

            if video_mode == "kling_image":
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                image_sources = urls_from_text + telegram_urls
                if not image_sources:
                    await message.reply_text("Добавь изображение для генерации видео.")
                    return
                description = cleaned_text or user_message or "Generate video from image"
                await self._history.add_message(str(chat.id), "user", user_message or "Generate video")
                await self._handle_kling_image(chat.id, message, description, image_sources[0], context)
                return

            if video_mode in {"hailuo_standard", "hailuo_pro"}:
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                image_sources = urls_from_text + telegram_urls
                if not image_sources:
                    await message.reply_text("Добавь изображение для генерации видео.")
                    return
                description = cleaned_text or user_message or "Generate video from image"
                await self._history.add_message(str(chat.id), "user", user_message or "Generate video")
                model = "hailuo/2-3-image-to-video-standard" if video_mode == "hailuo_standard" else "hailuo/2-3-image-to-video-pro"
                await self._handle_hailuo_image(chat.id, message, description, image_sources[0], model=model)
                return

            if video_mode == "wan_image":
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                image_sources = urls_from_text + telegram_urls
                if not image_sources:
                    await message.reply_text("Добавь изображение для генерации видео.")
                    return
                description = cleaned_text or user_message or "Generate video from image"
                await self._history.add_message(str(chat.id), "user", user_message or "Generate video")
                await self._handle_wan_image(chat.id, message, description, image_sources[0])
                return

            if video_mode in {"seedance_image_lite", "seedance_image_pro", "seedance_image_pro_fast"}:
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                image_sources = urls_from_text + telegram_urls
                if not image_sources:
                    await message.reply_text("Добавь изображение для генерации видео.")
                    return
                description = cleaned_text or user_message or "Generate video from image"
                await self._history.add_message(str(chat.id), "user", user_message or "Generate video")
                if video_mode == "seedance_image_lite":
                    model = "bytedance/v1-lite-image-to-video"
                elif video_mode == "seedance_image_pro":
                    model = "bytedance/v1-pro-image-to-video"
                else:
                    model = "bytedance/v1-pro-fast-image-to-video"
                await self._handle_seedance_image(chat.id, message, description, image_sources[0], model=model)
                return
            
            # Text-to-video
            if video_mode == "veo_text":
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Пожалуйста, опиши, какое видео нужно сгенерировать.")
                    return
                
                # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_video_request(chat.id, message, description, current_video_model)
                return

            if video_mode == "kling_text":
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Пожалуйста, опиши, какое видео нужно сгенерировать.")
                    return
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_kling_text(chat.id, message, description)
                return

            if video_mode == "wan_text":
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Пожалуйста, опиши, какое видео нужно сгенерировать.")
                    return
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_wan_text(chat.id, message, description)
                return

            if video_mode in {"seedance_text_lite", "seedance_text_pro"}:
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Пожалуйста, опиши, какое видео нужно сгенерировать.")
                    return
                await self._history.add_message(str(chat.id), "user", user_message)
                model = "bytedance/v1-lite-text-to-video" if video_mode == "seedance_text_lite" else "bytedance/v1-pro-text-to-video"
                await self._handle_seedance_text(chat.id, message, description, model=model)
                return

            if video_mode == "grok_text_video":
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Пожалуйста, опиши, какое видео нужно сгенерировать.")
                    return
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_grok_text_video(chat.id, message, description)
                return

            if video_mode == "grok_image_video":
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                image_sources = urls_from_text + telegram_urls
                description = cleaned_text or user_message or "Generate video from image"
                await self._history.add_message(str(chat.id), "user", user_message or "Generate video")
                # Передаем первый URL изображения, если есть, иначе None (будет использован task_id из промпта)
                image_url = image_sources[0] if image_sources else None
                await self._handle_grok_image_video(chat.id, message, description, image_url)
            return

        if mode in {"image_to_image", "nano_image", "gpt_image1", "qwen_image", "seedream_edit"}:
            media_group_id = getattr(message, "media_group_id", None)
            
            # If part of media group, accumulate images
            if media_group_id:
                if "media_group_data" not in context.chat_data:
                    context.chat_data["media_group_data"] = {}
                if media_group_id not in context.chat_data["media_group_data"]:
                    context.chat_data["media_group_data"][media_group_id] = {"urls": [], "text": "", "processed": False}
                
                group_data = context.chat_data["media_group_data"][media_group_id]
                
                # Extract and store image URLs from this message
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                    group_data["urls"].extend(telegram_urls)
                
                # Store caption/text from message with text
                if user_message and not group_data["text"]:
                    group_data["text"] = user_message
                
                # Skip if already processing or processed
                if group_data["processed"]:
                    return
                
                # Mark as processing IMMEDIATELY to prevent race condition
                group_data["processed"] = True
                
                # Wait a bit for other messages in the group to accumulate
                await asyncio.sleep(0.5)
                
                # Check if we have accumulated enough
                accumulated_urls = group_data["urls"]
                stored_text = group_data["text"]
                
                # Process if we have images and text
                if accumulated_urls and stored_text:
                    image_sources = urls_from_text + accumulated_urls
                    logger.debug("Media group image-to-image: urls={}", image_sources)
                    
                    description = cleaned_text if cleaned_text else stored_text
                    image_request = detect_image_request(description, force=True)
                    if not image_request:
                        await message.reply_text("Добавь больше деталей в описании.")
                        return
                    
                    image_request.prompt = description
                    image_request.image_urls = image_sources[:2]
                    
                    # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                    await self._history.add_message(str(chat.id), "user", stored_text)
                    await self._handle_image_request(chat.id, message, image_request, model=current_model, context=context)
                return
            
            # Single image (not part of media group)
            telegram_urls: list[str] = []
            if message.photo or getattr(message, "document", None):
                telegram_urls = await self._extract_image_urls(message, context)

            image_sources = urls_from_text + telegram_urls
            logger.debug("Single image-to-image: text_urls={} telegram_urls={}", urls_from_text, telegram_urls)
            if not image_sources and mode != "seedream_edit":
                await message.reply_text(
                    "Добавь хотя бы одно изображение (файл или ссылку) и опиши, что нужно получить на его основе."
                )
                return

            description = cleaned_text if cleaned_text else user_message
            if not description:
                await message.reply_text("Добавь текстовое описание того, что нужно получить.")
                return

            if mode == "seedream_edit":
                # Seedream edit: требуется хотя бы одно изображение
                if not image_sources:
                    await message.reply_text("Добавь хотя бы одно изображение для редактирования (файл или ссылку).")
                    return
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_seedream_edit(chat.id, message, description, image_sources[:10])
            else:
                image_request = detect_image_request(description, force=True)
                if not image_request:
                    await message.reply_text("Добавь больше деталей в описании, пожалуйста.")
                    return

                image_request.prompt = description
                image_request.image_urls = image_sources[:2]
                # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_image_request(chat.id, message, image_request, model=current_model, context=context)
            return

        if prompt_mode == "image_video_prompt":
            if not user_message:
                await message.reply_text("Опиши, для какого изображения или видео нужен промпт.")
                return

            try:
                await message.chat.send_action(action=ChatAction.TYPING)
                # Генерируем промпт через OpenAI на русском и английском
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "Ты помощник, который создает детальные промпты для генерации изображений и видео. "
                            "Ты должен создавать промпты на ДВУХ языках: сначала на русском, потом на английском. "
                            "Промпт на английском должен быть детальным и содержать все необходимые детали для качественной генерации. "
                            "Формат ответа:\n"
                            "**Промпт (русский):**\n[детальный промпт на русском языке]\n\n"
                            "**Prompt (English):**\n[detailed prompt in English]"
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Создай детальный промпт для генерации изображения или видео на основе следующего описания: {user_message}"
                    }
                ]
                generated_prompt = await self._openai.chat_completion(messages)
                generated_prompt = generated_prompt.strip()
            except Exception as exc:  # noqa: BLE001
                logger.exception("OpenAI prompt generation failed: {}", exc)
                await message.reply_text("Не удалось создать промпт. Попробуй позже.")
                # Не сбрасываем режим при ошибке, чтобы пользователь мог попробовать снова
                return

            await message.reply_text(
                "<b>Сгенерированный промпт:</b>\n\n"
                f"{generated_prompt}\n\n"
                "<i>Промпт готов к использованию для генерации изображения или видео.</i>",
                parse_mode=ParseMode.HTML,
            )
            await self._history.add_message(str(chat.id), "assistant", generated_prompt)
            # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию промптов
            return

        if prompt_mode == "grok_prompt":
            if not user_message:
                await message.reply_text("Опиши, какой промпт нужен для Grok Image.")
                return

            try:
                await message.chat.send_action(action=ChatAction.TYPING)
                grok_prompt = await self._openrouter.generate_grok_prompt(user_message)
            except Exception as exc:  # noqa: BLE001
                logger.exception("OpenRouter prompt generation failed: {}", exc)
                await message.reply_text("Не удалось получить промпт. Попробуй позже.")
                return

            await message.reply_text(
                "<b>Промпт для Grok Image:</b>\n"
                f"{grok_prompt}",
                parse_mode=ParseMode.HTML,
            )
            await self._history.add_message(str(chat.id), "assistant", grok_prompt)
            # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию промптов
            return

        if mode == "grok_upscale":
            task_id = cleaned_text or user_message
            if not task_id:
                await message.reply_text("Пожалуйста, отправь Task ID изображения Grok для апскейла.")
                return
            await self._history.add_message(str(chat.id), "user", user_message)
            await self._handle_grok_upscale(chat.id, message, task_id)
            return

        if mode in {"text_to_image", "nano_text", "gpt_text", "grok_text", "qwen_text", "flux_text", "seedream_text"}:
            # Обработка других режимов (seedream_text и т.д.)
            description = cleaned_text or user_message
            if not description:
                await message.reply_text("Пожалуйста, опиши, что нужно нарисовать.")
                return

            if mode == "seedream_text":
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_seedream_text(chat.id, message, description)
                return
            else:
                image_request = detect_image_request(description, force=True)
                if not image_request:
                    await message.reply_text("Добавь чуть больше деталей или уточни стиль/формат.")
                    return

                image_request.prompt = description
                # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_image_request(chat.id, message, image_request, model=current_model, context=context)
            return

        # Обработка генерации видео (veo_transition, veo_reference, veo_extend, sora2)
            if video_mode == "veo_transition":
                media_group_id = getattr(message, "media_group_id", None)
                generation_type = context.chat_data.get("video_generation_type", "FIRST_AND_LAST_FRAMES_2_VIDEO")
                
                if media_group_id:
                    if "media_group_data" not in context.chat_data:
                        context.chat_data["media_group_data"] = {}
                    if media_group_id not in context.chat_data["media_group_data"]:
                        context.chat_data["media_group_data"][media_group_id] = {"urls": [], "text": "", "processed": False}
                    
                    group_data = context.chat_data["media_group_data"][media_group_id]
                    
                    if message.photo or getattr(message, "document", None):
                        telegram_urls = await self._extract_image_urls(message, context)
                        group_data["urls"].extend(telegram_urls)
                    
                    if user_message and not group_data["text"]:
                        group_data["text"] = user_message
                    
                    if group_data["processed"]:
                        return
                    
                    group_data["processed"] = True
                    await asyncio.sleep(0.5)
                    
                    accumulated_urls = group_data["urls"]
                    stored_text = group_data["text"]
                    
                    if len(accumulated_urls) >= 2:
                        image_sources = urls_from_text + accumulated_urls
                        description = cleaned_text if cleaned_text else (stored_text or "Generate transition video")
                        # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                        context.chat_data["video_generation_type"] = None
                        await self._history.add_message(str(chat.id), "user", stored_text or "Generate transition video")
                        await self._handle_video_request(
                            chat.id, message, description, current_video_model,
                            image_urls=image_sources[:2],
                            generation_type=generation_type
                        )
                    else:
                        await message.reply_text(f"Нужно ровно 2 изображения. Получено: {len(accumulated_urls)}. Добавь ещё.")
                    return
                
                # Одиночные изображения
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                
                image_sources = urls_from_text + telegram_urls
                if len(image_sources) >= 2:
                    description = cleaned_text or user_message or "Generate transition video"
                    # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                    context.chat_data["video_generation_type"] = None
                    await self._history.add_message(str(chat.id), "user", user_message or "Generate transition video")
                    await self._handle_video_request(
                        chat.id, message, description, current_video_model,
                        image_urls=image_sources[:2],
                        generation_type=generation_type
                    )
                else:
                    await message.reply_text(f"Нужно ровно 2 изображения. Получено: {len(image_sources)}. Добавь ещё.")
                return

            # REFERENCE_2_VIDEO - генерация на основе референсных изображений
            if video_mode == "veo_reference":
                media_group_id = getattr(message, "media_group_id", None)
                generation_type = context.chat_data.get("video_generation_type", "REFERENCE_2_VIDEO")
                aspect_ratio = context.chat_data.get("video_aspect_ratio", "16:9")
                
                if media_group_id:
                    if "media_group_data" not in context.chat_data:
                        context.chat_data["media_group_data"] = {}
                    if media_group_id not in context.chat_data["media_group_data"]:
                        context.chat_data["media_group_data"][media_group_id] = {"urls": [], "text": "", "processed": False}
                    
                    group_data = context.chat_data["media_group_data"][media_group_id]
                    
                    if message.photo or getattr(message, "document", None):
                        telegram_urls = await self._extract_image_urls(message, context)
                        group_data["urls"].extend(telegram_urls)
                    
                    if user_message and not group_data["text"]:
                        group_data["text"] = user_message
                    
                    if group_data["processed"]:
                        return
                    
                    group_data["processed"] = True
                    await asyncio.sleep(0.5)
                    
                    accumulated_urls = group_data["urls"]
                    stored_text = group_data["text"]
                    
                    if 1 <= len(accumulated_urls) <= 3:
                        image_sources = urls_from_text + accumulated_urls
                        description = cleaned_text if cleaned_text else (stored_text or "Generate reference video")
                        # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                        context.chat_data["video_generation_type"] = None
                        context.chat_data["video_aspect_ratio"] = None
                        await self._history.add_message(str(chat.id), "user", stored_text or "Generate reference video")
                        await self._handle_video_request(
                            chat.id, message, description, current_video_model,
                            image_urls=image_sources[:3],
                            generation_type=generation_type,
                            aspect_ratio=aspect_ratio
                        )
                    else:
                        await message.reply_text(f"Нужно 1-3 изображения. Получено: {len(accumulated_urls)}.")
                    return
                
                # Одиночные изображения
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                
                image_sources = urls_from_text + telegram_urls
                if 1 <= len(image_sources) <= 3:
                    description = cleaned_text or user_message or "Generate reference video"
                    # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                    context.chat_data["video_generation_type"] = None
                    context.chat_data["video_aspect_ratio"] = None
                    await self._history.add_message(str(chat.id), "user", user_message or "Generate reference video")
                    await self._handle_video_request(
                        chat.id, message, description, current_video_model,
                        image_urls=image_sources[:3],
                        generation_type=generation_type,
                        aspect_ratio=aspect_ratio
                    )
                else:
                    await message.reply_text(f"Нужно 1-3 изображения. Получено: {len(image_sources)}.")
                return

            # Расширение видео
            if video_mode == "veo_extend":
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Отправь Task ID оригинального видео и опиши, как его расширить.")
                    return
                
                # Парсим task_id и промпт из сообщения
                # Формат: "task_id: описание" или просто task_id в начале
                task_id = None
                extend_prompt = description
                
                # Пытаемся найти task_id в формате "task_id: описание"
                if ":" in description:
                    parts = description.split(":", 1)
                    task_id = parts[0].strip()
                    extend_prompt = parts[1].strip() if len(parts) > 1 else ""
                else:
                    # Ищем task_id в начале сообщения (обычно начинается с veo_)
                    words = description.split()
                    if words and (words[0].startswith("veo_") or words[0].startswith("veo_extend_")):
                        task_id = words[0]
                        extend_prompt = " ".join(words[1:]) if len(words) > 1 else ""
                
                if not task_id:
                    await message.reply_text(
                        "Не найден Task ID. Используй формат:\n"
                        "<code>task_id: описание расширения</code>\n\n"
                        "Пример: <code>veo_task_abcdef123456: собака продолжает бежать</code>",
                        parse_mode=ParseMode.HTML
                    )
                    return
                
                if not extend_prompt:
                    await message.reply_text("Опиши, как расширить видео.")
                    return
                
                # Не сбрасываем режим, чтобы пользователь мог продолжить расширение
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_video_extend(chat.id, message, task_id, extend_prompt)
                return

        # Обработка генерации видео Sora 2
        if video_mode in {"sora2_text", "sora2_image", "sora2_pro_text", "sora2_pro_image", "sora2_remix", "sora2_storyboard"}:
            # Для image-to-video обрабатываем изображения
            if video_mode in {"sora2_image", "sora2_pro_image", "sora2_storyboard"}:
                media_group_id = getattr(message, "media_group_id", None)
                
                if media_group_id:
                    if "media_group_data" not in context.chat_data:
                        context.chat_data["media_group_data"] = {}
                    if media_group_id not in context.chat_data["media_group_data"]:
                        context.chat_data["media_group_data"][media_group_id] = {"urls": [], "text": "", "processed": False}
                    
                    group_data = context.chat_data["media_group_data"][media_group_id]
                    
                    if message.photo or getattr(message, "document", None):
                        telegram_urls = await self._extract_image_urls(message, context)
                        group_data["urls"].extend(telegram_urls)
                    
                    if user_message and not group_data["text"]:
                        group_data["text"] = user_message
                    
                    if group_data["processed"]:
                        return
                    
                    group_data["processed"] = True
                    await asyncio.sleep(0.5)
                    
                    accumulated_urls = group_data["urls"]
                    stored_text = group_data["text"]
                    
                    if video_mode == "sora2_storyboard":
                        # Storyboard может работать без промпта
                        description = cleaned_text if cleaned_text else (stored_text or "")
                        image_sources = urls_from_text + accumulated_urls
                        # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                        await self._history.add_message(str(chat.id), "user", stored_text or "Generate storyboard")
                        await self._handle_sora2_storyboard(chat.id, message, description, image_sources[:1] if image_sources else None)
                        return
                    elif accumulated_urls and (stored_text or cleaned_text):
                        image_sources = urls_from_text + accumulated_urls
                        description = cleaned_text if cleaned_text else (stored_text or "Generate video from image")
                        # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                        await self._history.add_message(str(chat.id), "user", stored_text or "Generate video")
                        await self._handle_sora2_video_request(
                            chat.id, message, description, current_video_model, image_urls=image_sources[:1]
                        )
                        return
                    else:
                        await message.reply_text("Добавь изображение и опиши, какое видео нужно сгенерировать.")
                        return
                
                # Одиночное изображение
                telegram_urls: list[str] = []
                if message.photo or getattr(message, "document", None):
                    telegram_urls = await self._extract_image_urls(message, context)
                
                image_sources = urls_from_text + telegram_urls
                
                if video_mode == "sora2_storyboard":
                    # Storyboard может работать без промпта
                    description = cleaned_text or user_message or ""
                    # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                    await self._history.add_message(str(chat.id), "user", user_message or "Generate storyboard")
                    await self._handle_sora2_storyboard(chat.id, message, description, image_sources[:1] if image_sources else None)
                    return
                elif image_sources:
                    description = cleaned_text or user_message or "Generate video from image"
                    # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                    await self._history.add_message(str(chat.id), "user", user_message or "Generate video")
                    await self._handle_sora2_video_request(
                        chat.id, message, description, current_video_model, image_urls=image_sources[:1]
                    )
                    return
                else:
                    await message.reply_text("Пожалуйста, добавь изображение для генерации видео.")
                    return
            
            # Text-to-video
            if video_mode in {"sora2_text", "sora2_pro_text"}:
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Пожалуйста, опиши, какое видео нужно сгенерировать.")
                    return
                
                # Не сбрасываем режим, чтобы пользователь мог продолжить генерацию
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_sora2_video_request(chat.id, message, description, current_video_model)
                return
            
            # Remix
            if video_mode == "sora2_remix":
                description = cleaned_text or user_message
                if not description:
                    await message.reply_text("Отправь Task ID оригинального видео Sora 2 и опиши, как его ремиксовать.")
                    return
                
                # Парсим task_id и промпт из сообщения
                task_id = None
                remix_prompt = description
                
                if ":" in description:
                    parts = description.split(":", 1)
                    task_id = parts[0].strip()
                    remix_prompt = parts[1].strip() if len(parts) > 1 else ""
                else:
                    words = description.split()
                    if words and len(words[0]) > 10:  # Task ID обычно длинный
                        task_id = words[0]
                        remix_prompt = " ".join(words[1:]) if len(words) > 1 else ""
                
                if not task_id:
                    await message.reply_text(
                        "Не найден Task ID. Используй формат:\n"
                        "<code>task_id: описание ремикса</code>\n\n"
                        "Пример: <code>281e5b0abcdef123456: измени стиль на аниме</code>",
                        parse_mode=ParseMode.HTML
                    )
                    return
                
                if not remix_prompt:
                    await message.reply_text("Опиши, как нужно ремиксовать видео.")
                    return
                
                # Не сбрасываем режим, чтобы пользователь мог продолжить ремикс
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_sora2_remix(chat.id, message, task_id, remix_prompt)
                return

        # Обработка поиска в интернете
        if search_mode:
            if not user_message:
                await message.reply_text("Пожалуйста, напиши поисковый запрос.")
                return
            
            # Не сбрасываем режим, чтобы пользователь мог продолжить поиск
            await self._history.add_message(str(chat.id), "user", user_message)
            await self._handle_search_request(chat.id, message, user_message)
            return

        # Обработка запросов погоды
        weather_mode = context.chat_data.get("weather_mode", False)
        if weather_mode:
            if not user_message:
                await message.reply_text("Пожалуйста, напиши название города для прогноза погоды.")
                return
            
            # Не сбрасываем режим, чтобы пользователь мог продолжить запрашивать погоду
            await self._history.add_message(str(chat.id), "user", user_message)
            await self._handle_weather_request(chat.id, message, user_message)
            return

        # Обработка Instagram
        instagram_mode = context.chat_data.get("instagram_mode", False)
        if instagram_mode:
            if not self._instagram_downloader:
                await message.reply_text("❌ Instagram Downloader недоступен. Проверьте установку parth-dl.")
                return
            
            # Ищем Instagram URL в сообщении
            instagram_urls = [url for url in urls_from_text if self._instagram_downloader.is_instagram_url(url)]
            
            if not instagram_urls:
                await message.reply_text(
                    "📷 <b>Instagram Downloader</b>\n\n"
                    "Пожалуйста, отправь ссылку на Instagram пост, Reels или профиль.\n\n"
                    "Примеры:\n"
                    "• https://www.instagram.com/p/ABC123/\n"
                    "• https://www.instagram.com/reel/XYZ456/\n"
                    "• https://www.instagram.com/username/",
                    parse_mode=ParseMode.HTML,
                )
                return
            
            # Обрабатываем первый найденный Instagram URL
            instagram_url = instagram_urls[0]
            await self._history.add_message(str(chat.id), "user", f"Instagram: {instagram_url}")
            await self._handle_instagram_request(chat.id, message, instagram_url)
            return
        
        telegram_mode = context.chat_data.get("telegram_mode", False)
        if telegram_mode:
            if not self._telegram_downloader:
                await message.reply_text("❌ Telegram Downloader недоступен.")
                return
            
            # Ищем Telegram URL в сообщении
            telegram_urls = [url for url in urls_from_text if self._telegram_downloader.is_telegram_url(url)]
            
            if not telegram_urls:
                await message.reply_text(
                    "💬 <b>Telegram Downloader</b>\n\n"
                    "Пожалуйста, отправь ссылку на сообщение в Telegram.\n\n"
                    "Формат ссылок:\n"
                    "• https://t.me/username/123 (публичные каналы/группы)\n"
                    "• https://t.me/c/chat_id/message_id (приватные каналы/группы)\n\n"
                    "<b>Важно:</b> Бот должен быть участником канала/группы.",
                    parse_mode=ParseMode.HTML,
                )
                return
            
            # Обрабатываем первый найденный Telegram URL
            telegram_url = telegram_urls[0]
            await self._history.add_message(str(chat.id), "user", f"Telegram: {telegram_url}")
            await self._handle_telegram_request(chat.id, message, telegram_url, context)
            return
        
        # Обработка YouTube
        youtube_mode = context.chat_data.get("youtube_mode", False)
        if youtube_mode:
            if not self._youtube_downloader:
                await message.reply_text("❌ YouTube Downloader недоступен. Проверьте установку yt-dlp.")
                return
            
            # Ищем YouTube URL в сообщении
            youtube_urls = [url for url in urls_from_text if self._youtube_downloader.is_youtube_url(url)]
            
            if not youtube_urls:
                await message.reply_text(
                    "📺 <b>YouTube Downloader</b>\n\n"
                    "Пожалуйста, отправь ссылку на YouTube видео.\n\n"
                    "Примеры:\n"
                    "• https://www.youtube.com/watch?v=VIDEO_ID\n"
                    "• https://youtu.be/VIDEO_ID\n"
                    "• https://www.youtube.com/shorts/VIDEO_ID",
                    parse_mode=ParseMode.HTML,
                )
                return
            
            # Обрабатываем первый найденный YouTube URL
            youtube_url = youtube_urls[0]
            await self._history.add_message(str(chat.id), "user", f"YouTube: {youtube_url}")
            await self._handle_youtube_request(chat.id, message, youtube_url)
            return

        # Обработка Upload And Cover Audio (Suno)
        audio_mode = context.chat_data.get("audio_mode")
        if audio_mode == "suno_upload_cover":
            # Определяем текущий шаг
            step_name, step_message = self._get_suno_upload_cover_next_step(context)
            
            # Обработка аудио файла (шаг 1)
            if step_name == "audio":
                audio_file_id = None
                if message.audio:
                    audio_file_id = message.audio.file_id
                elif message.document and message.document.mime_type and message.document.mime_type.startswith("audio/"):
                    audio_file_id = message.document.file_id
                elif message.voice:
                    audio_file_id = message.voice.file_id
                
                if audio_file_id:
                    # Проверяем длительность аудио (до 8 минут = 480 секунд)
                    audio_duration = None
                    if message.audio:
                        audio_duration = message.audio.duration
                    elif message.voice:
                        audio_duration = message.voice.duration
                    
                    if audio_duration and audio_duration > 480:  # 8 минут = 480 секунд
                        minutes = audio_duration // 60
                        seconds = audio_duration % 60
                        await message.reply_text(
                            f"❌ <b>Аудио файл слишком длинный</b>\n\n"
                            f"Длительность вашего файла: {minutes}:{seconds:02d}\n"
                            f"Максимальная длительность: 8 минут (8:00)\n\n"
                            f"Пожалуйста, загрузите более короткий файл.",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    
                    audio_url = await self._get_telegram_file_url(audio_file_id, context)
                    if audio_url:
                        duration_text = ""
                        if audio_duration:
                            minutes = audio_duration // 60
                            seconds = audio_duration % 60
                            duration_text = f"\nДлительность: {minutes}:{seconds:02d}"
                        
                        context.chat_data["suno_upload_cover_audio_url"] = audio_url
                        # Показываем следующий шаг
                        next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                        await message.reply_text(
                            f"✅ <b>Аудио файл загружен</b>{duration_text}\n\n"
                            f"{next_step_message}",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    else:
                        await message.reply_text(
                            "❌ <b>Не удалось получить URL аудио файла</b>\n\n"
                            "Попробуйте загрузить файл еще раз.",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                else:
                    # Пользователь отправил текст вместо аудио файла
                    await message.reply_text(
                        f"{step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Обработка модели (шаг 2)
            elif step_name == "model":
                if user_message and user_message.strip():
                    model = user_message.strip().upper()
                    valid_models = ["V3_5", "V4", "V4_5", "V4_5PLUS", "V5"]
                    if model in valid_models:
                        context.chat_data["suno_upload_cover_model"] = model
                        # Показываем следующий шаг
                        next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                        await message.reply_text(
                            f"✅ <b>Модель сохранена: {model}</b>\n\n"
                            f"{next_step_message}",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    else:
                        await message.reply_text(
                            f"⚠️ <b>Неверная модель</b>\n\n"
                            f"Доступные модели: V3_5, V4, V4_5, V4_5PLUS, V5\n\n"
                            f"{step_message}",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                else:
                    await message.reply_text(
                        f"{step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Обработка стилей (шаг 3)
            elif step_name == "style":
                if user_message and user_message.strip():
                    context.chat_data["suno_upload_cover_style"] = user_message.strip()
                    # Показываем следующий шаг
                    next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                    await message.reply_text(
                        f"✅ <b>Стили сохранены</b>\n\n"
                        f"{user_message.strip()}\n\n"
                        f"{next_step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
                else:
                    await message.reply_text(
                        f"{step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Обработка названия (шаг 4)
            elif step_name == "title":
                if user_message and user_message.strip():
                    context.chat_data["suno_upload_cover_title"] = user_message.strip()
                    # Показываем следующий шаг
                    next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                    await message.reply_text(
                        f"✅ <b>Название сохранено</b>\n\n"
                        f"{user_message.strip()}\n\n"
                        f"{next_step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
                else:
                    await message.reply_text(
                        f"{step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Обработка текста или инструментальной версии (шаг 5)
            elif step_name == "text_or_instrumental":
                if user_message and user_message.strip():
                    user_input = user_message.strip().lower()
                    if user_input == "instrumental":
                        context.chat_data["suno_upload_cover_instrumental"] = True
                        context.chat_data["suno_upload_cover_text"] = None
                        # Показываем следующий шаг
                        next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                        await message.reply_text(
                            f"✅ <b>Режим: инструментальная версия</b>\n\n"
                            f"{next_step_message}",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    else:
                        # Сохраняем текст
                        text_to_save = user_message.strip()
                        context.chat_data["suno_upload_cover_text"] = text_to_save
                        context.chat_data["suno_upload_cover_instrumental"] = False
                        # Показываем следующий шаг
                        next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                        await message.reply_text(
                            f"✅ <b>Текст сохранен</b>\n\n"
                            f"{text_to_save[:200]}{'...' if len(text_to_save) > 200 else ''}\n\n"
                            f"{next_step_message}",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                else:
                    await message.reply_text(
                        f"{step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Обработка необязательных параметров и запуск генерации (когда все обязательные параметры заполнены)
            elif step_name == "ready":
                # Проверяем, хочет ли пользователь настроить необязательные параметры
                if user_message and user_message.strip():
                    user_input = user_message.strip().lower()
                    
                    # Обработка вокала
                    if user_input in ["вокал", "vocal"]:
                        await message.reply_text(
                            "<b>Выберите тип вокала:</b>\n\n"
                            "• Напишите \"мужской\" для мужского вокала\n"
                            "• Напишите \"женский\" для женского вокала\n"
                            "• Или отправьте любое другое сообщение, чтобы пропустить этот параметр",
                            parse_mode=ParseMode.HTML,
                        )
                        context.chat_data["suno_upload_cover_waiting_for"] = "vocal"
                        return
                    
                    # Обработка исключения стилей
                    elif user_input in ["исключить стили", "исключить", "negative"]:
                        await message.reply_text(
                            "<b>Введите стили для исключения</b>\n\n"
                            "Напишите стили, которые нужно исключить из генерации кавера (например: Heavy Metal, Upbeat Drums).\n\n"
                            "Или отправьте любое другое сообщение, чтобы пропустить этот параметр.",
                            parse_mode=ParseMode.HTML,
                        )
                        context.chat_data["suno_upload_cover_waiting_for"] = "negative_tags"
                        return
                    
                    # Обработка выбора вокала (если пользователь в режиме ожидания)
                    elif context.chat_data.get("suno_upload_cover_waiting_for") == "vocal":
                        if user_input in ["мужской", "male", "m"]:
                            context.chat_data["suno_upload_cover_vocal"] = "m"
                            context.chat_data["suno_upload_cover_waiting_for"] = None
                            next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                            await message.reply_text(
                                "✅ <b>Вокал выбран: Мужской</b>\n\n"
                                f"{next_step_message}",
                                parse_mode=ParseMode.HTML,
                            )
                            return
                        elif user_input in ["женский", "female", "f"]:
                            context.chat_data["suno_upload_cover_vocal"] = "f"
                            context.chat_data["suno_upload_cover_waiting_for"] = None
                            next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                            await message.reply_text(
                                "✅ <b>Вокал выбран: Женский</b>\n\n"
                                f"{next_step_message}",
                                parse_mode=ParseMode.HTML,
                            )
                            return
                        else:
                            # Пропускаем вокал
                            context.chat_data["suno_upload_cover_waiting_for"] = None
                            next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                            await message.reply_text(
                                "⏭️ <b>Вокал пропущен</b>\n\n"
                                f"{next_step_message}",
                                parse_mode=ParseMode.HTML,
                            )
                            return
                    
                    # Обработка исключения стилей (если пользователь в режиме ожидания)
                    elif context.chat_data.get("suno_upload_cover_waiting_for") == "negative_tags":
                        context.chat_data["suno_upload_cover_negative_tags"] = user_message.strip()
                        context.chat_data["suno_upload_cover_waiting_for"] = None
                        next_step_name, next_step_message = self._get_suno_upload_cover_next_step(context)
                        await message.reply_text(
                            f"✅ <b>Исключаемые стили сохранены</b>\n\n"
                            f"{user_message.strip()}\n\n"
                            f"{next_step_message}",
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    
                    # Если пользователь отправил любое другое сообщение, запускаем генерацию
                    else:
                        # Все параметры заполнены, запускаем генерацию
                        saved_audio_url = context.chat_data.get("suno_upload_cover_audio_url")
                        model = context.chat_data.get("suno_upload_cover_model")
                        style = context.chat_data.get("suno_upload_cover_style")
                        title = context.chat_data.get("suno_upload_cover_title")
                        vocal = context.chat_data.get("suno_upload_cover_vocal")
                        instrumental = context.chat_data.get("suno_upload_cover_instrumental", False)
                        text = context.chat_data.get("suno_upload_cover_text")
                        negative_tags = context.chat_data.get("suno_upload_cover_negative_tags")
                        
                        vocal_text = "Мужской" if vocal == "m" else ("Женский" if vocal == "f" else "не выбран")
                        instrumental_text = "инструментальная" if instrumental else "с вокалом"
                        negative_text = f", исключить стили - {negative_tags}" if negative_tags else ""
                        text_info = f", текст - {text[:50]}{'...' if len(text) > 50 else ''}" if text else ""
                        
                        await message.reply_text(
                            f"🎵 <b>Отправляю запрос в Suno</b> – модель <b>{model}</b>: создаю кавер трека:\n\n"
                            f"Название - {title}\n"
                            f"Стили - {style}\n"
                            f"Режим - {instrumental_text}{text_info}\n"
                            f"Вокал - {vocal_text}{negative_text}",
                            parse_mode=ParseMode.HTML,
                        )
                        
                        await self._history.add_message(str(chat.id), "user", f"Upload And Cover: {title}")
                        await self._handle_suno_upload_cover(chat.id, message, saved_audio_url, context)
                        return
                else:
                    # Показываем текущий шаг
                    await message.reply_text(
                        f"{step_message}",
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Если шаг не определен, показываем текущий шаг
            else:
                await message.reply_text(
                    f"{step_message}",
                    parse_mode=ParseMode.HTML,
                )
                return
            
            audio_file_id = None
            audio_url = None
            
            # Проверяем наличие аудио файла в сообщении
            if message.audio:
                audio_file_id = message.audio.file_id
            elif message.document and message.document.mime_type and message.document.mime_type.startswith("audio/"):
                audio_file_id = message.document.file_id
            elif message.voice:
                audio_file_id = message.voice.file_id
            
            # Если есть аудио файл, проверяем длительность и получаем его URL
            if audio_file_id:
                # Проверяем длительность аудио (до 8 минут = 480 секунд)
                audio_duration = None
                if message.audio:
                    audio_duration = message.audio.duration
                elif message.voice:
                    audio_duration = message.voice.duration
                elif message.document:
                    # Для document длительность может быть недоступна, пропускаем проверку
                    pass
                
                if audio_duration and audio_duration > 480:  # 8 минут = 480 секунд
                    minutes = audio_duration // 60
                    seconds = audio_duration % 60
                    await message.reply_text(
                        f"❌ <b>Аудио файл слишком длинный</b>\n\n"
                        f"Длительность вашего файла: {minutes}:{seconds:02d}\n"
                        f"Максимальная длительность для Upload And Cover: 8 минут (8:00)\n\n"
                        f"Пожалуйста, загрузите более короткий файл.",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
                
                audio_url = await self._get_telegram_file_url(audio_file_id, context)
                if audio_url:
                    duration_text = ""
                    if audio_duration:
                        minutes = audio_duration // 60
                        seconds = audio_duration % 60
                        duration_text = f"\nДлительность: {minutes}:{seconds:02d}"
                    
                    context.chat_data["suno_upload_cover_audio_url"] = audio_url
                    await message.reply_text(
                        f"✅ <b>Аудио файл загружен</b>{duration_text}\n\n"
                        "Продолжите настройку параметров для создания кавера.",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
                else:
                    await message.reply_text(
                        "❌ <b>Не удалось получить URL аудио файла</b>\n\n"
                        "Попробуйте загрузить файл еще раз.",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Проверяем, все ли параметры заполнены и отправляем запрос
            # Проверяем обязательные параметры
            model = context.chat_data.get("suno_upload_cover_model")
            style = context.chat_data.get("suno_upload_cover_style")
            title = context.chat_data.get("suno_upload_cover_title")
            vocal = context.chat_data.get("suno_upload_cover_vocal")
            instrumental = context.chat_data.get("suno_upload_cover_instrumental", False)
            text = context.chat_data.get("suno_upload_cover_text")
            negative_tags = context.chat_data.get("suno_upload_cover_negative_tags")
            
            # Проверяем обязательные параметры (модель, стили, название, текст/инструментальная)
            missing_required = []
            filled_required = []
            
            if not model:
                missing_required.append("модель")
            else:
                filled_required.append(f"✅ Модель: {model}")
            
            if not style:
                missing_required.append("стили")
            else:
                filled_required.append(f"✅ Стили: {style[:50]}{'...' if len(style) > 50 else ''}")
            
            if not title:
                missing_required.append("название")
            else:
                filled_required.append(f"✅ Название: {title}")
            
            if not instrumental and not text:
                missing_required.append("текст (если не instrumental)")
            else:
                if instrumental:
                    filled_required.append("✅ Режим: инструментальная")
                if text:
                    filled_required.append(f"✅ Текст: {text[:50]}{'...' if len(text) > 50 else ''}")
            
            # Если есть незаполненные обязательные параметры
            if missing_required:
                # Формируем последовательные инструкции
                instructions = []
                
                if "модель" in missing_required:
                    instructions.append("1️⃣ <b>Выберите модель:</b>\n   Нажмите кнопку «Выбрать модель» и выберите одну из моделей (V3_5, V4, V4_5, V4_5PLUS, V5)")
                
                if "стили" in missing_required:
                    instructions.append("2️⃣ <b>Укажите стили:</b>\n   Нажмите кнопку «Стили» и введите музыкальные стили для кавера (например: Jazz, Classical, Electronic, Pop, Rock, Hip-hop)")
                
                if "название" in missing_required:
                    instructions.append("3️⃣ <b>Введите название:</b>\n   Нажмите кнопку «Название» и введите название для вашего кавера")
                
                if "текст (если не instrumental)" in missing_required:
                    instructions.append("4️⃣ <b>Выберите режим:</b>\n   Нажмите кнопку «Текст (если не instrumental)» и введите текст песни ИЛИ нажмите кнопку «Instrumental» для инструментальной версии без слов")
                
                instructions_text = "\n\n".join(instructions)
                filled_text = "\n".join(filled_required) if filled_required else "Пока ничего не заполнено"
                
                await message.reply_text(
                    f"📋 <b>Заполните обязательные параметры</b>\n\n"
                    f"<b>Уже заполнено:</b>\n{filled_text}\n\n"
                    f"<b>Что нужно сделать:</b>\n\n{instructions_text}",
                    reply_markup=get_suno_upload_cover_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return
            
            # Все обязательные параметры заполнены
            # Проверяем, были ли уже показаны необязательные параметры
            optional_shown = context.chat_data.get("suno_upload_cover_optional_shown", False)
            
            # Если необязательные параметры еще не были показаны, показываем их один раз
            if not optional_shown:
                optional_info = []
                if not vocal:
                    optional_info.append("• <b>Вокал</b> - выберите мужской или женский вокал (необязательно)")
                else:
                    vocal_text = "Мужской" if vocal == "m" else "Женский"
                    optional_info.append(f"✅ Вокал: {vocal_text}")
                
                if not negative_tags:
                    optional_info.append("• <b>Исключить стили</b> - укажите стили, которые нужно исключить (необязательно)")
                else:
                    optional_info.append(f"✅ Исключить стили: {negative_tags[:50]}{'...' if len(negative_tags) > 50 else ''}")
                
                has_optional = not vocal or not negative_tags
                if has_optional:
                    optional_text = "\n".join(optional_info)
                    context.chat_data["suno_upload_cover_optional_shown"] = True
                    await message.reply_text(
                        f"✅ <b>Все обязательные параметры заполнены!</b>\n\n"
                        f"<b>Дополнительные параметры (необязательно):</b>\n{optional_text}\n\n"
                        f"Вы можете заполнить их сейчас или просто отправить любое сообщение, чтобы запустить создание кавера с текущими параметрами.",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
            
            # Все параметры заполнены, показываем итоговое сообщение
            vocal_text = "Мужской" if vocal == "m" else ("Женский" if vocal == "f" else "не выбран")
            instrumental_text = "инструментальная" if instrumental else "с вокалом"
            negative_text = f", исключить стили - {negative_tags}" if negative_tags else ""
            text_info = f", текст - {text}" if text else ""
            
            await message.reply_text(
                f"🎵 <b>Отправляю запрос в Suno</b> – модель <b>{model}</b>: создаю кавер трека:\n\n"
                f"Название - {title}\n"
                f"Стили - {style}\n"
                f"Режим - {instrumental_text}\n"
                f"Вокал - {vocal_text}{text_info}{negative_text}.",
                parse_mode=ParseMode.HTML,
            )
            
            await self._history.add_message(str(chat.id), "user", f"Upload And Cover: {title}")
            await self._handle_suno_upload_cover(chat.id, message, saved_audio_url, context)
            return
        
        # Обработка генерации аудио (Suno) - другие режимы
        if audio_mode:
            # Для Simple режима проверяем наличие модели и промпта
            if audio_mode == "suno_simple":
                if not user_message or not user_message.strip():
                    await message.reply_text("Пожалуйста, опишите, какую музыку нужно создать.")
                    return
                
                # Проверяем, выбрана ли модель
                selected_model = context.chat_data.get("suno_model")
                if not selected_model:
                    await message.reply_text(
                        "⚠️ <b>Не выбрана модель</b>\n\n"
                        "Пожалуйста, нажмите кнопку «Выбрать модель» и выберите модель для генерации.",
                        reply_markup=get_suno_simple_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
                
                # Получаем флаг instrumental
                instrumental = context.chat_data.get("suno_instrumental", False)
                
                # Показываем итоговое сообщение перед отправкой
                instrumental_suffix = ", без слов" if instrumental else ""
                await message.reply_text(
                    f"🎵 <b>Отправляю запрос в Suno</b> – модель <b>{selected_model}</b>: вы хотите получить трек {user_message}{instrumental_suffix}.",
                    parse_mode=ParseMode.HTML,
                )
                
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_suno_request(chat.id, message, user_message, audio_mode, context)
                return
            elif audio_mode == "suno_custom":
                # Для Custom режима обрабатываем ввод параметров
                waiting_for = context.chat_data.get("suno_custom_waiting_for")
                
                if waiting_for == "text":
                    # Сохраняем текст песни
                    context.chat_data["suno_custom_text"] = user_message
                    context.chat_data["suno_custom_waiting_for"] = None
                    await message.reply_text(
                        f"✅ <b>Текст песни сохранен</b>\n\n"
                        f"{user_message}\n\n"
                        "Продолжите настройку параметров.",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
                
                elif waiting_for == "title":
                    # Сохраняем название
                    context.chat_data["suno_custom_title"] = user_message
                    context.chat_data["suno_custom_waiting_for"] = None
                    await message.reply_text(
                        f"✅ <b>Название сохранено</b>\n\n"
                        f"{user_message}\n\n"
                        "Продолжите настройку параметров.",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
                
                elif waiting_for == "style":
                    # Сохраняем стили
                    context.chat_data["suno_custom_style"] = user_message
                    context.chat_data["suno_custom_waiting_for"] = None
                    await message.reply_text(
                        f"✅ <b>Стили сохранены</b>\n\n"
                        f"{user_message}\n\n"
                        "Продолжите настройку параметров.",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
                
                elif waiting_for == "negative_tags":
                    # Сохраняем исключаемые стили
                    context.chat_data["suno_custom_negative_tags"] = user_message
                    context.chat_data["suno_custom_waiting_for"] = None
                    await message.reply_text(
                        f"✅ <b>Исключаемые стили сохранены</b>\n\n"
                        f"{user_message}\n\n"
                        "Продолжите настройку параметров.",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                    return
                
                else:
                    # Проверяем, все ли обязательные параметры заполнены
                    model = context.chat_data.get("suno_custom_model")
                    text = context.chat_data.get("suno_custom_text")
                    title = context.chat_data.get("suno_custom_title")
                    style = context.chat_data.get("suno_custom_style")
                    vocal = context.chat_data.get("suno_custom_vocal")
                    negative_tags = context.chat_data.get("suno_custom_negative_tags")
                    
                    # Проверяем обязательные параметры
                    missing_params = []
                    if not model:
                        missing_params.append("модель")
                    if not text:
                        missing_params.append("текст песни")
                    if not title:
                        missing_params.append("название")
                    if not style:
                        missing_params.append("стили")
                    if not vocal:
                        missing_params.append("вокал")
                    
                    if missing_params:
                        missing_text = ", ".join(missing_params)
                        await message.reply_text(
                            f"⚠️ <b>Не заполнены обязательные параметры:</b> {missing_text}\n\n"
                            "Пожалуйста, заполните все обязательные параметры перед отправкой.",
                            reply_markup=get_suno_custom_menu(),
                            parse_mode=ParseMode.HTML,
                        )
                        return
                    
                    # Все параметры заполнены, показываем итоговое сообщение
                    vocal_text = "Мужской" if vocal == "m" else "Женский"
                    negative_text = f", исключить стили - {negative_tags}" if negative_tags else ""
                    
                    await message.reply_text(
                        f"🎵 <b>Отправляю запрос в Suno</b> – модель <b>{model}</b>: вы хотите получить следующий трек:\n\n"
                        f"Название - {title}\n"
                        f"Текст – направляю на генерацию указанный вами, стили - {style}, вокал - {vocal_text}{negative_text}.",
                        parse_mode=ParseMode.HTML,
                    )
                    
                    # Формируем промпт для отправки (текст песни)
                    await self._history.add_message(str(chat.id), "user", f"Custom: {text}")
                    await self._handle_suno_request(chat.id, message, text, audio_mode, context)
                    return
            else:
                # Для других режимов (старые) - обычная обработка
                if not user_message:
                    await message.reply_text("Пожалуйста, опиши, какую музыку нужно создать.")
                    return
                
                await self._history.add_message(str(chat.id), "user", user_message)
                await self._handle_suno_request(chat.id, message, user_message, audio_mode, context)
            return

        if not user_message:
            await message.reply_text("Не удалось обработать сообщение. Попробуй ещё раз.")
            return

        await self._history.add_message(str(chat.id), "user", user_message)

        image_request = detect_image_request(user_message)
        if image_request:
            await self._handle_image_request(chat.id, message, image_request, context=context)
            return

        await self._handle_text_request(chat.id, message, user_message)

    async def _resolve_message_text(self, message, context: ContextTypes.DEFAULT_TYPE) -> str:
        if message.text:
            return message.text.strip()

        if message.voice:
            voice = message.voice
            file = await context.bot.get_file(voice.file_id)
            with tempfile.TemporaryDirectory() as tmpdir:
                temp_path = Path(tmpdir) / "voice.ogg"
                await file.download_to_drive(custom_path=str(temp_path))
                try:
                    transcript = await self._openai.transcribe_audio(str(temp_path))
                    return transcript.strip()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Failed to transcribe voice message: {}", exc)
                    return ""

        if message.audio:
            audio = message.audio
            file = await context.bot.get_file(audio.file_id)
            with tempfile.TemporaryDirectory() as tmpdir:
                temp_path = Path(tmpdir) / (audio.file_name or "audio.m4a")
                await file.download_to_drive(custom_path=str(temp_path))
                try:
                    transcript = await self._openai.transcribe_audio(str(temp_path))
                    return transcript.strip()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Failed to transcribe audio message: {}", exc)
                    return ""

        if message.caption:
            return message.caption.strip()

        return ""

    async def _handle_text_request(self, chat_id: int, message, user_message: str) -> None:
        history = await self._history.get_recent_messages(str(chat_id))
        conversation_payload = [{"role": entry.role, "content": entry.content} for entry in history]
        conversation_payload.append({"role": "user", "content": user_message})

        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            assistant_reply = await self._openai.chat_completion(conversation_payload)
        except Exception as exc:  # noqa: BLE001
            logger.exception("OpenAI chat completion failed: {}", exc)
            await message.reply_text("Не удалось получить ответ от модели. Попробуй позже.")
            return

        await self._history.add_message(str(chat_id), "assistant", assistant_reply)
        await message.reply_text(assistant_reply, parse_mode=ParseMode.HTML)

    async def _handle_image_request(
        self,
        chat_id: int,
        message,
        image_request: ImageRequest,
        model: str = "nano-banana",
        context: ContextTypes.DEFAULT_TYPE | None = None,
    ) -> None:
        if model == "nano-banana":
            model_title = "Nana Banana"
        elif model == "nano-banana-pro":
            model_title = "Nana Banana Pro"
        elif model == "gpt-image-1":
            model_title = "GPT Image 1 (edit)"
        elif model == "gpt-image-1-text":
            model_title = "GPT Image 1 (text-to-image)"
        elif model == "grok-imagine":
            model_title = "Grok Imagine (text-to-image)"
        elif model == "qwen-image":
            model_title = "Qwen Image"
        elif model == "flux-1.1-pro":
            model_title = "Flux 1.1 Pro (text-to-image)"
        else:
            model_title = "Fal Model"
        await message.reply_text(
            f"Запрос принял. Отправляю изображение на генерацию в {model_title}. "
            "Потребуется примерно 30 секунд — скоро пришлю его сюда."
        )

        prompt = image_request.prompt
        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_PHOTO)
            if model == "nano-banana-pro":
                # Используем Nana Banana Pro через Kie.ai
                if not self._nana_banana_pro:
                    raise RuntimeError("Kie.ai API недоступен. Проверьте KIE_API_KEY.")
                
                # Получаем параметры из image_request или используем значения по умолчанию
                aspect_ratio = image_request.aspect_ratio or "1:1"
                resolution = "1K"  # По умолчанию
                output_format = image_request.output_format or "png"
                
                # Если context доступен, берем параметры из него
                if context:
                    resolution = context.chat_data.get("nana_banana_pro_resolution", "1K")
                    if not image_request.output_format:
                        output_format = context.chat_data.get("nana_banana_pro_output_format", "png")
                
                # Получаем URL изображений для референса (если есть)
                image_input = image_request.image_urls or []
                
                # Создаем задачу генерации
                task_id = await self._nana_banana_pro.generate_image(
                    prompt=prompt,
                    image_input=image_input if image_input else None,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    output_format=output_format,
                )
                
                await message.reply_text(
                    f"🎨 <b>Генерация изображения запущена</b>\n\n"
                    f"Task ID: <code>{task_id}</code>\n\n"
                    f"Ожидаю результат...",
                    parse_mode=ParseMode.HTML,
                )
                
                # Ожидаем результат
                image_urls = await self._nana_banana_pro.wait_for_result(task_id)
                
                if not image_urls:
                    await message.reply_text("❌ Не удалось получить результат генерации.")
                    return
                
                # Отправляем первое изображение (обычно одно)
                image_url = image_urls[0]
                output_format = output_format
            elif model == "grok-imagine":
                # Используем только Kie.ai
                if not self._grok_kie:
                    raise RuntimeError("Kie.ai API недоступен. Проверьте KIE_API_KEY.")
                image_url = await self._grok_kie.generate_image(
                    prompt=prompt,
                    aspect_ratio=image_request.aspect_ratio,
                )
                output_format = "png"
            elif model == "qwen-image":
                # Используем Qwen Image через Kie.ai
                if not self._qwen_image:
                    raise RuntimeError("Kie.ai API недоступен. Проверьте KIE_API_KEY.")
                
                # Проверяем, есть ли изображения для image-to-image режима
                image_urls = image_request.image_urls or []
                if image_urls:
                    # Image-to-image режим
                    image_url = await self._qwen_image.generate_image(
                        prompt=prompt,
                        aspect_ratio=image_request.aspect_ratio,
                        image_url=image_urls[0],
                        strength=0.8,
                        output_format=image_request.output_format or "png",
                    )
                else:
                    # Text-to-image режим
                    image_url = await self._qwen_image.generate_image(
                        prompt=prompt,
                        aspect_ratio=image_request.aspect_ratio,
                        output_format=image_request.output_format or "png",
                    )
                output_format = image_request.output_format or "png"
            elif model == "flux-1.1-pro":
                # Используем Flux 1.1 Pro через Replicate
                if not self._flux:
                    raise RuntimeError("Replicate API недоступен. Проверьте REPLICATE_API_KEY.")
                
                # Flux лучше работает с английскими промптами, переводим если нужно
                translated_prompt = prompt
                try:
                    # Проверяем, есть ли кириллица в промпте
                    has_cyrillic = any('\u0400' <= char <= '\u04FF' for char in prompt)
                    if has_cyrillic:
                        logger.info("Переводим промпт на английский для Flux...")
                        translation_messages = [
                            {
                                "role": "system",
                                "content": (
                                    "Ты профессиональный переводчик. Переведи следующий промпт для генерации изображения "
                                    "с русского на английский язык. Сохрани все детали, стиль и технические термины. "
                                    "Переведи максимально точно и естественно, чтобы результат был понятен для AI модели генерации изображений."
                                )
                            },
                            {
                                "role": "user",
                                "content": f"Переведи этот промпт на английский: {prompt}"
                            }
                        ]
                        translated_prompt = await self._openai.chat_completion(translation_messages)
                        translated_prompt = translated_prompt.strip()
                        logger.info(f"Оригинальный промпт: {prompt}")
                        logger.info(f"Переведенный промпт: {translated_prompt}")
                except Exception as e:
                    logger.warning(f"Не удалось перевести промпт, используем оригинал: {e}")
                    # Используем оригинальный промпт, если перевод не удался
                
                image_url = await self._flux.generate_image(
                    prompt=translated_prompt,
                    aspect_ratio=image_request.aspect_ratio,
                    output_format=image_request.output_format or "webp",  # webp по умолчанию для лучшего качества
                    output_quality=80,  # Высокое качество
                    safety_tolerance=2,  # Стандартный уровень безопасности
                    prompt_upsampling=True,  # Улучшение промпта для лучшего результата
                )
                output_format = image_request.output_format or "png"
            else:
                image_url = await self._fal.generate_image(
                    prompt=prompt,
                    aspect_ratio=image_request.aspect_ratio,
                    output_format=image_request.output_format,
                    style=image_request.style,
                    image_urls=image_request.image_urls,
                    model=model,
                )
                output_format = image_request.output_format
        except NanaBananaProTimeoutError as exc:
            task_id = exc.task_id if hasattr(exc, 'task_id') else str(exc)
            await message.reply_text(
                f"⏱️ <b>Таймаут ожидания результата</b>\n\n"
                f"Task ID: <code>{task_id}</code>\n\n"
                f"Попробуйте проверить статус позже или запустить генерацию заново.",
                parse_mode=ParseMode.HTML,
            )
            return
        except GrokTimeoutError as exc:
            prediction_id = exc.task_id if hasattr(exc, 'task_id') else (exc.prediction_id if hasattr(exc, 'prediction_id') else str(exc))
            callback_data = f"grok_status:{prediction_id}"
            logger.info(f"Создание кнопки 'Проверить статус' с callback_data: {callback_data}")
            
            button = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "Проверить статус",
                            callback_data=callback_data,
                        )
                    ]
                ]
            )
            logger.info(f"Кнопка создана, отправка сообщения с кнопкой...")
            await message.reply_text(
                "Генерация занимает больше времени, чем обычно. Нажми кнопку, чтобы проверить статус.",
                reply_markup=button,
            )
            logger.info(f"Сообщение с кнопкой отправлено. Callback data: {callback_data}")
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Image generation failed for model {}: {}", model, exc)
            
            # Формируем более информативное сообщение об ошибке
            error_msg = str(exc)
            if "Kie.ai вернул внутреннюю ошибку" in error_msg:
                # Используем сообщение из исключения, если оно уже содержит детали
                user_message = error_msg
            elif "internal error" in error_msg.lower():
                user_message = (
                    "❌ Kie.ai вернул внутреннюю ошибку.\n\n"
                    "Возможные причины:\n"
                    "• Промпт нарушает политику контента\n"
                    "• Временные проблемы на стороне сервиса\n"
                    "• Попробуйте изменить промпт"
                )
            else:
                user_message = f"❌ Не удалось сгенерировать изображение: {error_msg}"
            
            await message.reply_text(user_message)
            return

        caption = (
            f"<b>Готово!</b>\n"
            f"Формат: {output_format}\n"
            f"Соотношение сторон: {image_request.aspect_ratio}"
        )
        if image_request.style:
            caption += f"\nСтиль: {image_request.style}"

        await message.reply_photo(photo=image_url, caption=caption, parse_mode=ParseMode.HTML)
        await self._history.add_message(str(chat_id), "assistant", f"[image_generated] {image_url}")
        await message.reply_text(
            "Вот ссылка на изображение: "
            f"{image_url}\n"
            "Её можно использовать для дальнейшего редактирования в режиме image-to-image.",
            disable_web_page_preview=True,
        )
        await message.reply_text(
            "Хочешь попробовать другую модель? Вернись в меню изображений.",
            reply_markup=get_image_menu(),
        )

    async def _handle_flux_kontext_edit(
        self,
        chat_id: int,
        message,
        image_url: str,
        edit_prompt: str,
    ) -> None:
        """
        Обрабатывает запрос на редактирование изображения через Flux Kontext Pro.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            image_url: URL изображения для редактирования
            edit_prompt: Текст промпта, описывающий как изменить изображение
        """
        if not self._flux_kontext:
            await message.reply_text("❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY.")
            return
        
        await message.reply_text(
            "Запрос принят. Отправляю изображение на редактирование в Flux Kontext Pro. "
            "Обработка занимает примерно 30-60 секунд — скоро пришлю результат."
        )
        
        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_PHOTO)
            
            # Переводим промпт на английский для лучшего качества
            translated_prompt = edit_prompt
            try:
                has_cyrillic = any('\u0400' <= char <= '\u04FF' for char in edit_prompt)
                if has_cyrillic:
                    logger.info("Переводим промпт редактирования на английский для Flux Kontext Pro...")
                    translation_messages = [
                        {
                            "role": "system",
                            "content": (
                                "Ты профессиональный переводчик. Переведи следующий промпт для редактирования изображения "
                                "с русского на английский язык. Сохрани все детали и технические термины. "
                                "Переведи максимально точно, чтобы результат был понятен для AI модели редактирования изображений."
                            )
                        },
                        {
                            "role": "user",
                            "content": f"Переведи этот промпт редактирования на английский: {edit_prompt}"
                        }
                    ]
                    translated_prompt = await self._openai.chat_completion(translation_messages)
                    translated_prompt = translated_prompt.strip()
                    logger.info(f"Оригинальный промпт: {edit_prompt}")
                    logger.info(f"Переведенный промпт: {translated_prompt}")
            except Exception as e:
                logger.warning(f"Не удалось перевести промпт, используем оригинал: {e}")
            
            # Редактируем изображение
            edited_image_url = await self._flux_kontext.edit_image(
                image_url=image_url,
                prompt=translated_prompt,
            )
            
            caption = (
                f"<b>Готово! Изображение отредактировано</b>\n"
                f"Модель: Flux Kontext Pro\n"
                f"Изменения: {edit_prompt}"
            )
            
            await message.reply_photo(photo=edited_image_url, caption=caption, parse_mode=ParseMode.HTML)
            await self._history.add_message(str(chat_id), "assistant", f"[image_edited] {edited_image_url}")
            await message.reply_text(
                f"Вот ссылка на отредактированное изображение: {edited_image_url}\n"
                "Её можно использовать для дальнейшего редактирования.",
                disable_web_page_preview=True,
            )
            await message.reply_text(
                "Хочешь попробовать другую модель? Вернись в меню изображений.",
                reply_markup=get_image_menu(),
            )
            
        except FluxKontextTimeoutError as exc:
            prediction_id = exc.prediction_id
            callback_data = f"flux_kontext_status:{prediction_id}"
            logger.info(f"Создание кнопки 'Проверить статус' для Flux Kontext Pro с callback_data: {callback_data}")
            
            button = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "Проверить статус",
                            callback_data=callback_data,
                        )
                    ]
                ]
            )
            await message.reply_text(
                "Редактирование изображения занимает больше времени, чем обычно. Нажми кнопку, чтобы проверить статус.",
                reply_markup=button,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Flux Kontext Pro editing failed: {}", exc)
            error_msg = str(exc)
            if "moderation" in error_msg.lower() or "content policy" in error_msg.lower():
                user_message = (
                    "❌ Промпт редактирования нарушает политику контента.\n\n"
                    "Попробуй изменить описание редактирования."
                )
            elif "internal error" in error_msg.lower():
                user_message = (
                    "❌ Replicate вернул внутреннюю ошибку.\n\n"
                    "Возможные причины:\n"
                    "• Временные проблемы на стороне сервиса\n"
                    "• Попробуйте позже или измените промпт"
                )
            else:
                user_message = f"❌ Не удалось отредактировать изображение: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_video_request(
        self,
        chat_id: int,
        message,
        prompt: str,
        model: str = "veo3_fast",
        aspect_ratio: str = "16:9",
        image_urls: list[str] | None = None,
        generation_type: str | None = None,
    ) -> None:
        """
        Обрабатывает запрос на генерацию видео через Veo 3.1.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            prompt: Текст промпта для генерации видео
            model: Модель (veo3 или veo3_fast)
            aspect_ratio: Соотношение сторон (16:9, 9:16)
            image_urls: Список URL изображений для image-to-video режима
            generation_type: Тип генерации (TEXT_2_VIDEO, FIRST_AND_LAST_FRAMES_2_VIDEO, REFERENCE_2_VIDEO)
        """
        if not self._veo:
            await message.reply_text("❌ Kie.ai API недоступен. Проверьте KIE_API_KEY.")
            return
        
        model_title = "Veo 3.1 Quality" if model == "veo3" else "Veo 3.1 Fast"
        
        # Определяем тип генерации, если не указан
        if not generation_type:
            if image_urls:
                if len(image_urls) == 2:
                    generation_type = "FIRST_AND_LAST_FRAMES_2_VIDEO"
                else:
                    generation_type = "TEXT_2_VIDEO"  # Для одного изображения используем стандартный режим
            else:
                generation_type = "TEXT_2_VIDEO"
        
        await message.reply_text(
            f"Запрос принят. Отправляю видео на генерацию в {model_title}. "
            "Генерация видео занимает больше времени, чем изображения — обычно 2-5 минут. "
            "Я пришлю видео, когда оно будет готово."
        )
        
        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_VIDEO)
            
            # Создаем задачу генерации видео
            task_id = await self._veo.generate_video(
                prompt=prompt,
                model=model,
                generation_type=generation_type,
                aspect_ratio=aspect_ratio,
                image_urls=image_urls,
                enable_translation=True,  # Автоматический перевод на английский
            )
            
            logger.info(f"Задача генерации видео создана, task_id: {task_id}")
            
            # Ожидаем завершения генерации
            video_url = await self._veo.wait_for_video(task_id)
            
            caption = (
                f"<b>Готово!</b>\n"
                f"Модель: {model_title}\n"
                f"Соотношение сторон: {aspect_ratio}\n"
                f"Task ID: <code>{task_id}</code>"
            )
            
            await message.reply_video(video=video_url, caption=caption, parse_mode=ParseMode.HTML)
            await self._history.add_message(str(chat_id), "assistant", f"[video_generated] {video_url}")
            await message.reply_text(
                f"<b>Ссылка на видео:</b> {video_url}\n\n"
                f"<b>Task ID:</b> <code>{task_id}</code>\n\n"
                "Используй этот Task ID для расширения видео через кнопку \"Расширить видео Veo 3.1\".",
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
            await message.reply_text(
                "Хочешь попробовать другую модель? Вернись в меню видео.",
                reply_markup=get_video_menu(),
            )
            
        except VeoTimeoutError as exc:
            task_id = exc.task_id
            callback_data = f"veo_status:{task_id}"
            logger.info(f"Создание кнопки 'Проверить статус' для Veo с callback_data: {callback_data}")
            
            button = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "Проверить статус",
                            callback_data=callback_data,
                        )
                    ]
                ]
            )
            await message.reply_text(
                "Генерация видео занимает больше времени, чем обычно. Нажми кнопку, чтобы проверить статус.",
                reply_markup=button,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Video generation failed for model {}: {}", model, exc)
            error_msg = str(exc)
            if "internal error" in error_msg.lower():
                user_message = (
                    "❌ Kie.ai вернул внутреннюю ошибку.\n\n"
                    "Возможные причины:\n"
                    "• Промпт нарушает политику контента\n"
                    "• Временные проблемы на стороне сервиса\n"
                    "• Попробуйте изменить промпт"
                )
            else:
                user_message = f"❌ Не удалось сгенерировать видео: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_video_extend(
        self,
        chat_id: int,
        message,
        original_task_id: str,
        extend_prompt: str,
    ) -> None:
        """
        Обрабатывает запрос на расширение существующего видео Veo 3.1.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            original_task_id: Task ID оригинального видео
            extend_prompt: Текст промпта, описывающий как расширить видео
        """
        if not self._veo:
            await message.reply_text("❌ Kie.ai API недоступен. Проверьте KIE_API_KEY.")
            return
        
        await message.reply_text(
            "Запрос принят. Отправляю задачу на расширение видео Veo 3.1. "
            "Генерация расширенного видео занимает больше времени — обычно 2-5 минут. "
            "Я пришлю видео, когда оно будет готово."
        )
        
        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_VIDEO)
            
            # Создаем задачу расширения видео
            task_id = await self._veo.extend_video(
                original_task_id=original_task_id,
                prompt=extend_prompt,
            )
            
            logger.info(f"Задача расширения видео создана, task_id: {task_id}")
            
            # Ожидаем завершения генерации
            video_url = await self._veo.wait_for_video(task_id)
            
            caption = (
                f"<b>Готово! Расширенное видео</b>\n"
                f"Оригинальный Task ID: <code>{original_task_id}</code>\n"
                f"Новый Task ID: <code>{task_id}</code>"
            )
            
            await message.reply_video(video=video_url, caption=caption, parse_mode=ParseMode.HTML)
            await self._history.add_message(str(chat_id), "assistant", f"[video_extended] {video_url}")
            await message.reply_text(
                f"<b>Ссылка на расширенное видео:</b> {video_url}\n\n"
                f"<b>Новый Task ID:</b> <code>{task_id}</code>\n\n"
                "Используй этот Task ID для дальнейшего расширения видео через кнопку \"Расширить видео Veo 3.1\".",
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
            await message.reply_text(
                "Хочешь попробовать другую модель? Вернись в меню видео.",
                reply_markup=get_video_menu(),
            )
            
        except VeoTimeoutError as exc:
            task_id = exc.task_id
            callback_data = f"veo_status:{task_id}"
            logger.info(f"Создание кнопки 'Проверить статус' для расширения Veo с callback_data: {callback_data}")
            
            button = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "Проверить статус",
                            callback_data=callback_data,
                        )
                    ]
                ]
            )
            await message.reply_text(
                "Расширение видео занимает больше времени, чем обычно. Нажми кнопку, чтобы проверить статус.",
                reply_markup=button,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Video extension failed: {}", exc)
            error_msg = str(exc)
            if "not found" in error_msg.lower() or "404" in error_msg.lower():
                user_message = (
                    "❌ Оригинальное видео не найдено.\n\n"
                    "Возможные причины:\n"
                    "• Task ID указан неверно\n"
                    "• Видео было удалено или истек срок хранения\n"
                    "• Видео было создано более 14 дней назад"
                )
            elif "internal error" in error_msg.lower():
                user_message = (
                    "❌ Kie.ai вернул внутреннюю ошибку.\n\n"
                    "Возможные причины:\n"
                    "• Промпт нарушает политику контента\n"
                    "• Временные проблемы на стороне сервиса\n"
                    "• Попробуйте изменить промпт"
                )
            else:
                user_message = f"❌ Не удалось расширить видео: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_sora2_video_request(
        self,
        chat_id: int,
        message,
        prompt: str,
        model: str = "sora-2-text-to-video",
        aspect_ratio: str = "landscape",
        n_frames: str = "10",
        image_urls: list[str] | None = None,
    ) -> None:
        """
        Обрабатывает запрос на генерацию видео через Sora 2.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            prompt: Текст промпта для генерации видео
            model: Модель (sora-2-text-to-video, sora-2-image-to-video, sora-2-pro-text-to-video, sora-2-pro-image-to-video)
            aspect_ratio: Соотношение сторон (portrait или landscape)
            n_frames: Длительность видео (10 или 15 секунд)
            image_urls: Список URL изображений для image-to-video режима
        """
        if not self._sora2:
            await message.reply_text("❌ Kie.ai API недоступен. Проверьте KIE_API_KEY.")
            return
        
        model_title = {
            "sora-2-text-to-video": "Sora 2",
            "sora-2-image-to-video": "Sora 2 (Image-to-Video)",
            "sora-2-pro-text-to-video": "Sora 2 Pro",
            "sora-2-pro-image-to-video": "Sora 2 Pro (Image-to-Video)",
        }.get(model, model)
        
        await message.reply_text(
            f"Запрос принят. Отправляю видео на генерацию в {model_title}. "
            "Генерация видео занимает больше времени, чем изображения — обычно 2-5 минут. "
            "Я пришлю видео, когда оно будет готово."
        )
        
        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_VIDEO)
            
            # Переводим промпт на английский
            translated_prompt = prompt
            try:
                has_cyrillic = any('\u0400' <= char <= '\u04FF' for char in prompt)
                if has_cyrillic:
                    translation_messages = [
                        {
                            "role": "system",
                            "content": (
                                "Ты профессиональный переводчик. Переведи следующий промпт для генерации видео "
                                "с русского на английский язык. Сохрани все детали, стиль и технические термины. "
                                "Переведи максимально точно и естественно, чтобы результат был понятен для AI модели генерации видео."
                            )
                        },
                        {
                            "role": "user",
                            "content": f"Переведи этот промпт на английский: {prompt}"
                        }
                    ]
                    translated_prompt = await self._openai.chat_completion(translation_messages)
                    translated_prompt = translated_prompt.strip()
                    logger.info(f"Оригинальный промпт: {prompt}")
                    logger.info(f"Переведенный промпт: {translated_prompt}")
            except Exception as e:
                logger.warning(f"Не удалось перевести промпт, используем оригинал: {e}")
            
            # Генерируем видео
            if image_urls:
                task_id = await self._sora2.generate_image_to_video(
                    prompt=translated_prompt,
                    image_urls=image_urls,
                    model=model,
                    aspect_ratio=aspect_ratio,
                    n_frames=n_frames,
                )
            else:
                task_id = await self._sora2.generate_text_to_video(
                    prompt=translated_prompt,
                    model=model,
                    aspect_ratio=aspect_ratio,
                    n_frames=n_frames,
                )
            
            logger.info(f"Задача генерации видео Sora 2 создана, task_id: {task_id}")
            
            video_url = await self._sora2.wait_for_video(task_id)
            
            caption = (
                f"<b>Готово!</b>\n"
                f"Модель: {model_title}\n"
                f"Соотношение сторон: {aspect_ratio}\n"
                f"Длительность: {n_frames} секунд\n"
                f"Task ID: <code>{task_id}</code>"
            )
            
            await message.reply_video(video=video_url, caption=caption, parse_mode=ParseMode.HTML)
            await self._history.add_message(str(chat_id), "assistant", f"[video_generated] {video_url}")
            await message.reply_text(
                f"<b>Ссылка на видео:</b> {video_url}\n\n"
                f"<b>Task ID:</b> <code>{task_id}</code>\n\n"
                "Используй этот Task ID для ремикса видео через кнопку \"Sora 2 Remix\".",
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
            await message.reply_text(
                "Хочешь попробовать другую модель? Вернись в меню видео.",
                reply_markup=get_video_menu(),
            )
            
        except Sora2TimeoutError as exc:
            task_id = exc.task_id
            callback_data = f"sora2_status:{task_id}"
            logger.info(f"Создание кнопки 'Проверить статус' для Sora 2 с callback_data: {callback_data}")
            
            button = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "Проверить статус",
                            callback_data=callback_data,
                        )
                    ]
                ]
            )
            await message.reply_text(
                "Генерация видео занимает больше времени, чем обычно. Нажми кнопку, чтобы проверить статус.",
                reply_markup=button,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Sora 2 video generation failed for model {}: {}", model, exc)
            error_msg = str(exc)
            if "internal error" in error_msg.lower():
                user_message = (
                    "❌ Kie.ai вернул внутреннюю ошибку.\n\n"
                    "Возможные причины:\n"
                    "• Промпт нарушает политику контента\n"
                    "• Временные проблемы на стороне сервиса\n"
                    "• Попробуйте изменить промпт"
                )
            else:
                user_message = f"❌ Не удалось сгенерировать видео: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_sora2_remix(
        self,
        chat_id: int,
        message,
        original_task_id: str,
        remix_prompt: str,
    ) -> None:
        """
        Обрабатывает запрос на ремикс видео Sora 2.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            original_task_id: Task ID оригинального видео Sora 2
            remix_prompt: Текст промпта для ремикса
        """
        if not self._sora2:
            await message.reply_text("❌ Kie.ai API недоступен. Проверьте KIE_API_KEY.")
            return
        
        await message.reply_text(
            "Запрос принят. Отправляю задачу на ремикс видео Sora 2. "
            "Генерация ремикса занимает больше времени — обычно 2-5 минут. "
            "Я пришлю видео, когда оно будет готово."
        )
        
        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_VIDEO)
            
            # Переводим промпт на английский
            translated_prompt = remix_prompt
            try:
                has_cyrillic = any('\u0400' <= char <= '\u04FF' for char in remix_prompt)
                if has_cyrillic:
                    translation_messages = [
                        {
                            "role": "system",
                            "content": (
                                "Ты профессиональный переводчик. Переведи следующий промпт для ремикса видео "
                                "с русского на английский язык. Сохрани все детали и технические термины."
                            )
                        },
                        {
                            "role": "user",
                            "content": f"Переведи этот промпт ремикса на английский: {remix_prompt}"
                        }
                    ]
                    translated_prompt = await self._openai.chat_completion(translation_messages)
                    translated_prompt = translated_prompt.strip()
                    logger.info(f"Оригинальный промпт ремикса: {remix_prompt}")
                    logger.info(f"Переведенный промпт ремикса: {translated_prompt}")
            except Exception as e:
                logger.warning(f"Не удалось перевести промпт ремикса, используем оригинал: {e}")
            
            task_id = await self._sora2.remix_video(
                task_id=original_task_id,
                prompt=translated_prompt,
            )
            
            logger.info(f"Задача ремикса видео Sora 2 создана, task_id: {task_id}")
            
            video_url = await self._sora2.wait_for_video(task_id)
            
            caption = (
                f"<b>Готово! Ремикс видео Sora 2</b>\n"
                f"Оригинальный Task ID: <code>{original_task_id}</code>\n"
                f"Новый Task ID: <code>{task_id}</code>"
            )
            
            await message.reply_video(video=video_url, caption=caption, parse_mode=ParseMode.HTML)
            await self._history.add_message(str(chat_id), "assistant", f"[video_remixed] {video_url}")
            await message.reply_text(
                f"<b>Ссылка на ремикс видео:</b> {video_url}\n\n"
                f"<b>Новый Task ID:</b> <code>{task_id}</code>\n\n"
                "Используй этот Task ID для дальнейшего ремикса.",
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
            await message.reply_text(
                "Хочешь попробовать другую модель? Вернись в меню видео.",
                reply_markup=get_video_menu(),
            )
            
        except Sora2TimeoutError as exc:
            task_id = exc.task_id
            callback_data = f"sora2_status:{task_id}"
            logger.info(f"Создание кнопки 'Проверить статус' для ремикса Sora 2 с callback_data: {callback_data}")
            
            button = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "Проверить статус",
                            callback_data=callback_data,
                        )
                    ]
                ]
            )
            await message.reply_text(
                "Ремикс видео занимает больше времени, чем обычно. Нажми кнопку, чтобы проверить статус.",
                reply_markup=button,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Sora 2 remix failed: {}", exc)
            error_msg = str(exc)
            if "not found" in error_msg.lower() or "404" in error_msg.lower():
                user_message = (
                    "❌ Оригинальное видео не найдено.\n\n"
                    "Возможные причины:\n"
                    "• Task ID указан неверно\n"
                    "• Видео было создано более 6 часов назад\n"
                    "• Видео было удалено"
                )
            elif "internal error" in error_msg.lower():
                user_message = (
                    "❌ Kie.ai вернул внутреннюю ошибку.\n\n"
                    "Возможные причины:\n"
                    "• Промпт нарушает политику контента\n"
                    "• Временные проблемы на стороне сервиса\n"
                    "• Попробуйте изменить промпт"
                )
            else:
                user_message = f"❌ Не удалось ремиксовать видео: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_sora2_storyboard(
        self,
        chat_id: int,
        message,
        prompt: str = "",
        image_urls: list[str] | None = None,
    ) -> None:
        """
        Обрабатывает запрос на генерацию storyboard через Sora 2 Pro.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            prompt: Опциональный текст промпта
            image_urls: Опциональный список URL изображений
        """
        if not self._sora2:
            await message.reply_text("❌ Kie.ai API недоступен. Проверьте KIE_API_KEY.")
            return
        
        await message.reply_text(
            "Запрос принят. Отправляю задачу на генерацию storyboard Sora 2 Pro. "
            "Генерация занимает обычно 2-5 минут. Я пришлю видео, когда оно будет готово."
        )
        
        try:
            await message.chat.send_action(action=ChatAction.UPLOAD_VIDEO)
            
            task_id = await self._sora2.generate_storyboard(
                n_frames="15",  # По умолчанию 15 секунд
                image_urls=image_urls,
                aspect_ratio="landscape",
            )
            
            logger.info(f"Задача генерации storyboard Sora 2 создана, task_id: {task_id}")
            
            video_url = await self._sora2.wait_for_video(task_id)
            
            caption = (
                f"<b>Готово! Storyboard Sora 2 Pro</b>\n"
                f"Task ID: <code>{task_id}</code>"
            )
            
            await message.reply_video(video=video_url, caption=caption, parse_mode=ParseMode.HTML)
            await self._history.add_message(str(chat_id), "assistant", f"[storyboard_generated] {video_url}")
            await message.reply_text(
                f"<b>Ссылка на storyboard:</b> {video_url}\n\n"
                f"<b>Task ID:</b> <code>{task_id}</code>",
                parse_mode=ParseMode.HTML,
                disable_web_page_preview=True,
            )
            await message.reply_text(
                "Хочешь попробовать другую модель? Вернись в меню видео.",
                reply_markup=get_video_menu(),
            )
            
        except Sora2TimeoutError as exc:
            task_id = exc.task_id
            callback_data = f"sora2_status:{task_id}"
            logger.info(f"Создание кнопки 'Проверить статус' для storyboard Sora 2 с callback_data: {callback_data}")
            
            button = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "Проверить статус",
                            callback_data=callback_data,
                        )
                    ]
                ]
            )
            await message.reply_text(
                "Генерация storyboard занимает больше времени, чем обычно. Нажми кнопку, чтобы проверить статус.",
                reply_markup=button,
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Sora 2 storyboard generation failed: {}", exc)
            error_msg = str(exc)
            if "internal error" in error_msg.lower():
                user_message = (
                    "❌ Kie.ai вернул внутреннюю ошибку.\n\n"
                    "Возможные причины:\n"
                    "• Временные проблемы на стороне сервиса\n"
                    "• Попробуйте позже"
                )
            else:
                user_message = f"❌ Не удалось сгенерировать storyboard: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_search_request(
        self,
        chat_id: int,
        message,
        query: str,
    ) -> None:
        """
        Обрабатывает запрос на поиск в интернете через Google Custom Search API.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            query: Поисковый запрос
        """
        if not self._google_search:
            await message.reply_text("❌ Google Search API недоступен. Проверьте настройки.")
            return
        
        await message.reply_text("🔍 Ищу информацию в интернете...")
        
        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            
            results = await self._google_search.search(query, num_results=10, language="ru")
            
            if not results:
                await message.reply_text(
                    "❌ По вашему запросу ничего не найдено. Попробуйте изменить формулировку."
                )
                return
            
            # Форматируем результаты
            response_text = f"<b>🔍 Результаты поиска:</b> <i>\"{query}\"</i>\n\n"
            
            for idx, result in enumerate(results[:10], 1):
                title = result.get("title", "Без названия")
                link = result.get("link", "")
                snippet = result.get("snippet", "Нет описания")
                display_link = result.get("displayLink", "")
                
                # Ограничиваем длину snippet для читаемости
                if len(snippet) > 200:
                    snippet = snippet[:200] + "..."
                
                response_text += (
                    f"<b>{idx}. {title}</b>\n"
                    f"<code>{display_link}</code>\n"
                    f"{snippet}\n"
                    f"<a href=\"{link}\">Открыть →</a>\n\n"
                )
            
            # Разбиваем на части, если сообщение слишком длинное (Telegram лимит ~4096 символов)
            max_length = 4000
            if len(response_text) > max_length:
                parts = []
                current_part = f"<b>🔍 Результаты поиска:</b> <i>\"{query}\"</i>\n\n"
                
                for idx, result in enumerate(results[:10], 1):
                    title = result.get("title", "Без названия")
                    link = result.get("link", "")
                    snippet = result.get("snippet", "Нет описания")
                    display_link = result.get("displayLink", "")
                    
                    if len(snippet) > 200:
                        snippet = snippet[:200] + "..."
                    
                    result_text = (
                        f"<b>{idx}. {title}</b>\n"
                        f"<code>{display_link}</code>\n"
                        f"{snippet}\n"
                        f"<a href=\"{link}\">Открыть →</a>\n\n"
                    )
                    
                    if len(current_part) + len(result_text) > max_length:
                        parts.append(current_part)
                        current_part = result_text
                    else:
                        current_part += result_text
                
                if current_part:
                    parts.append(current_part)
                
                for part in parts:
                    await message.reply_text(part, parse_mode=ParseMode.HTML, disable_web_page_preview=True)
            else:
                await message.reply_text(response_text, parse_mode=ParseMode.HTML, disable_web_page_preview=True)
            
            await self._history.add_message(str(chat_id), "assistant", f"[search_results] {len(results)} results for: {query}")
            
        except Exception as exc:  # noqa: BLE001
            logger.exception("Google Search failed: {}", exc)
            error_msg = str(exc)
            if "quota" in error_msg.lower() or "limit" in error_msg.lower():
                user_message = (
                    "❌ Превышен лимит запросов к Google Search API.\n\n"
                    "Попробуйте позже или проверьте настройки API."
                )
            else:
                user_message = f"❌ Не удалось выполнить поиск: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_instagram_request(
        self,
        chat_id: int,
        message,
        instagram_url: str,
    ) -> None:
        """
        Обрабатывает запрос на скачивание контента из Instagram.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            instagram_url: URL Instagram поста/Reels/профиля
        """
        if not self._instagram_downloader:
            await message.reply_text("❌ Instagram Downloader недоступен. Проверьте установку parth-dl.")
            return
        
        content_type = self._instagram_downloader.get_content_type(instagram_url)
        type_names = {
            'post': 'пост',
            'reel': 'Reels',
            'igtv': 'IGTV',
            'profile': 'профиль'
        }
        type_name = type_names.get(content_type, 'контент')
        
        await message.reply_text(f"📷 Скачиваю {type_name} из Instagram...")
        
        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            
            # Скачиваем медиа
            result = await self._instagram_downloader.download_media(instagram_url)
            
            if not result.get('success'):
                error = result.get('error', 'Неизвестная ошибка')
                await message.reply_text(
                    f"❌ <b>Ошибка скачивания</b>\n\n"
                    f"{error}\n\n"
                    f"Проверьте, что:\n"
                    f"• Ссылка корректна\n"
                    f"• Пост/Reels публичный\n"
                    f"• У вас есть доступ к интернету",
                    parse_mode=ParseMode.HTML,
                )
                return
            
            media_paths = result.get('media_paths', [])
            caption = result.get('caption', '')
            username = result.get('username', '')
            
            if not media_paths:
                await message.reply_text(
                    "❌ Медиафайлы не найдены. Возможно, пост пустой или недоступен."
                )
                return
            
            # Формируем подпись
            media_caption = ""
            if username:
                media_caption += f"👤 @{username}\n\n"
            if caption:
                # Ограничиваем длину подписи (Telegram лимит ~1024 символа)
                if len(caption) > 1000:
                    caption = caption[:1000] + "..."
                media_caption += f"{caption}\n\n"
            media_caption += f"📷 Скачано из Instagram"
            
            # Отправляем медиафайлы
            sent_count = 0
            for media_path in media_paths:
                try:
                    media_file = Path(media_path)
                    if not media_file.exists():
                        logger.warning(f"Файл не найден: {media_path}")
                        continue
                    
                    # Определяем тип файла по расширению
                    ext = media_file.suffix.lower()
                    
                    if ext in ['.mp4', '.avi', '.mov', '.webm']:
                        # Видео
                        with open(media_file, 'rb') as video_file:
                            await message.reply_video(
                                video=video_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    elif ext in ['.jpg', '.jpeg', '.png', '.webp', '.gif']:
                        # Изображение
                        with open(media_file, 'rb') as photo_file:
                            await message.reply_photo(
                                photo=photo_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    else:
                        # Другие типы файлов отправляем как документ
                        with open(media_file, 'rb') as doc_file:
                            await message.reply_document(
                                document=doc_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    
                    sent_count += 1
                    
                    # Небольшая задержка между отправками
                    if sent_count < len(media_paths):
                        await asyncio.sleep(0.5)
                        
                except Exception as exc:
                    logger.exception("Ошибка отправки медиафайла: {}", exc)
                    continue
            
            if sent_count > 0:
                await message.reply_text(
                    f"✅ <b>Готово!</b> Скачано {sent_count} медиафайл(ов) из Instagram.",
                    parse_mode=ParseMode.HTML,
                )
                await self._history.add_message(
                    str(chat_id), 
                    "assistant", 
                    f"[instagram] {type_name}: {sent_count} файлов"
                )
            else:
                await message.reply_text(
                    "❌ Не удалось отправить медиафайлы. Попробуйте еще раз."
                )
            
            # Удаляем временную директорию и файлы после отправки
            temp_dir = result.get('temp_dir')
            if temp_dir:
                try:
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    logger.info(f"Временная директория удалена: {temp_dir}")
                except Exception as cleanup_exc:
                    logger.warning(f"Не удалось удалить временную директорию: {cleanup_exc}")
            
        except Exception as exc:
            logger.exception("Ошибка при скачивании Instagram контента: {}", exc)
            await message.reply_text(
                f"❌ <b>Ошибка</b>\n\n"
                f"Не удалось скачать контент из Instagram:\n"
                f"{str(exc)}\n\n"
                f"Попробуйте позже или проверьте ссылку.",
                parse_mode=ParseMode.HTML,
            )
    
    async def _handle_telegram_request(
        self,
        chat_id: int,
        message,
        telegram_url: str,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """
        Обрабатывает запрос на скачивание медиа из Telegram сообщения.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            telegram_url: URL Telegram сообщения
            context: Контекст Telegram для доступа к боту
        """
        if not self._telegram_downloader:
            await message.reply_text("❌ Telegram Downloader недоступен.")
            return
        
        # Парсим ссылку
        link_info = self._telegram_downloader.parse_telegram_link(telegram_url)
        if not link_info:
            await message.reply_text(
                "❌ <b>Неверный формат ссылки</b>\n\n"
                "Проверьте формат ссылки:\n"
                "• https://t.me/username/123\n"
                "• https://t.me/c/chat_id/message_id",
                parse_mode=ParseMode.HTML,
            )
            return
        
        chat_identifier = link_info['chat_identifier']
        message_id = int(link_info['message_id'])
        is_private_chat = link_info['is_private_chat']
        
        await message.reply_text("💬 Скачиваю медиа из Telegram...")
        
        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            
            # Скачиваем медиа
            result = await self._telegram_downloader.download_media_from_message(
                bot=context.bot,
                chat_identifier=chat_identifier,
                message_id=message_id,
                is_private_chat=is_private_chat
            )
            
            if not result.get('success'):
                error = result.get('error', 'Неизвестная ошибка')
                await message.reply_text(
                    f"❌ <b>Ошибка скачивания</b>\n\n"
                    f"{error}\n\n"
                    f"Проверьте, что:\n"
                    f"• Ссылка корректна\n"
                    f"• Бот добавлен в канал/группу\n"
                    f"• Сообщение существует\n"
                    f"• У бота есть доступ к сообщению",
                    parse_mode=ParseMode.HTML,
                )
                return
            
            media_paths = result.get('media_paths', [])
            caption = result.get('caption', '')
            media_type = result.get('media_type', '')
            
            if not media_paths:
                await message.reply_text(
                    "❌ Медиафайлы не найдены. Возможно, в сообщении нет медиа."
                )
                return
            
            # Формируем подпись
            media_caption = ""
            if caption:
                # Ограничиваем длину подписи (Telegram лимит ~1024 символа)
                if len(caption) > 1000:
                    caption = caption[:1000] + "..."
                media_caption += f"{caption}\n\n"
            media_caption += f"💬 Скачано из Telegram"
            
            # Отправляем медиафайлы
            sent_count = 0
            for media_path in media_paths:
                try:
                    media_file = Path(media_path)
                    if not media_file.exists():
                        logger.warning(f"Файл не найден: {media_path}")
                        continue
                    
                    # Определяем тип файла по расширению и media_type
                    ext = media_file.suffix.lower()
                    
                    if media_type == "video" or ext in ['.mp4', '.avi', '.mov', '.webm']:
                        # Видео
                        with open(media_file, 'rb') as video_file:
                            await message.reply_video(
                                video=video_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    elif media_type == "photo" or ext in ['.jpg', '.jpeg', '.png', '.webp', '.gif']:
                        # Изображение
                        with open(media_file, 'rb') as photo_file:
                            await message.reply_photo(
                                photo=photo_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    elif media_type == "audio" or ext in ['.mp3', '.m4a', '.ogg', '.wav']:
                        # Аудио
                        with open(media_file, 'rb') as audio_file:
                            await message.reply_audio(
                                audio=audio_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    elif media_type == "voice":
                        # Голосовое сообщение
                        with open(media_file, 'rb') as voice_file:
                            await message.reply_voice(
                                voice=voice_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    else:
                        # Другие типы файлов отправляем как документ
                        with open(media_file, 'rb') as doc_file:
                            await message.reply_document(
                                document=doc_file,
                                caption=media_caption if sent_count == 0 else None,
                                parse_mode=ParseMode.HTML,
                            )
                    
                    sent_count += 1
                    
                except Exception as file_exc:
                    logger.exception(f"Ошибка при отправке файла {media_path}: {file_exc}")
                    continue
            
            if sent_count == 0:
                await message.reply_text("❌ Не удалось отправить медиафайлы.")
            else:
                await self._history.add_message(str(chat_id), "assistant", f"[telegram_download] {sent_count} files")
            
            # Удаляем временную директорию
            temp_dir = result.get('temp_dir')
            if temp_dir:
                try:
                    temp_dir.cleanup()  # TemporaryDirectory имеет метод cleanup()
                    logger.info(f"Временная директория удалена")
                except Exception as cleanup_exc:
                    logger.warning(f"Не удалось удалить временную директорию: {cleanup_exc}")
            
        except Exception as exc:
            logger.exception("Ошибка при скачивании Telegram контента: {}", exc)
            await message.reply_text(
                f"❌ <b>Ошибка</b>\n\n"
                f"Не удалось скачать контент из Telegram.\n\n"
                f"Ошибка: {str(exc)}",
                parse_mode=ParseMode.HTML,
            )
    
    async def _handle_youtube_request(
        self,
        chat_id: int,
        message,
        youtube_url: str,
    ) -> None:
        """
        Обрабатывает запрос на скачивание видео с YouTube.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            youtube_url: URL YouTube видео
        """
        if not self._youtube_downloader:
            await message.reply_text("❌ YouTube Downloader недоступен. Проверьте установку yt-dlp.")
            return
        
        await message.reply_text("📺 Скачиваю видео с YouTube...")
        
        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            
            # Скачиваем видео
            download_result = await self._youtube_downloader.download_video(youtube_url, quality="best", audio_only=False)
            
            if not download_result.get('success'):
                error = download_result.get('error', 'Неизвестная ошибка')
                await message.reply_text(
                    f"❌ <b>Ошибка скачивания</b>\n\n"
                    f"{error}\n\n"
                    f"Проверьте, что:\n"
                    f"• Ссылка корректна\n"
                    f"• Видео доступно\n"
                    f"• У вас есть доступ к интернету",
                    parse_mode=ParseMode.HTML,
                )
                return
            
            video_path = download_result.get('video_path')
            title = download_result.get('title', 'YouTube Video')
            duration = download_result.get('duration', 0)
            width = download_result.get('width')
            height = download_result.get('height')
            thumbnail_path = download_result.get('thumbnail')
            video_codec = download_result.get('video_codec')
            audio_codec = download_result.get('audio_codec')
            file_size = download_result.get('file_size')
            
            logger.info(f"[YouTube Send] Подготовка к отправке: title='{title}', duration={duration}, resolution={width}x{height}")
            logger.info(f"[YouTube Send] Кодеки: video={video_codec}, audio={audio_codec}")
            logger.info(f"[YouTube Send] Размер файла: {file_size / (1024 * 1024):.2f} MB" if file_size else "[YouTube Send] Размер файла: неизвестно")
            
            if not video_path:
                await message.reply_text(
                    "❌ Видеофайл не найден. Возможно, произошла ошибка при скачивании."
                )
                return
            
            # Формируем подпись
            media_caption = f"📺 <b>{title}</b>\n\n"
            if duration > 0:
                minutes = duration // 60
                seconds = duration % 60
                media_caption += f"⏱ Длительность: {minutes}:{seconds:02d}\n\n"
            media_caption += "📺 Скачано с YouTube"
            
            # Отправляем видео
            try:
                video_file = Path(video_path)
                if not video_file.exists():
                    logger.warning(f"Видеофайл не найден: {video_path}")
                    await message.reply_text("❌ Видеофайл не найден после скачивания.")
                    return
                
                # Проверяем размер файла (Telegram лимит ~50MB для видео)
                file_size = video_file.stat().st_size
                max_size = 50 * 1024 * 1024  # 50 MB
                min_size = 1024  # Минимум 1 KB - проверка, что файл не пустой
                
                if file_size < min_size:
                    logger.error(f"Видеофайл слишком маленький или поврежден: {file_size} bytes")
                    await message.reply_text(
                        f"❌ <b>Ошибка</b>\n\n"
                        f"Видеофайл поврежден или не скачался полностью.\n"
                        f"Размер файла: {file_size} bytes\n\n"
                        f"Попробуйте еще раз.",
                        parse_mode=ParseMode.HTML,
                    )
                    # Удаляем временную директорию
                    temp_dir = result.get('temp_dir')
                    if temp_dir:
                        try:
                            import shutil
                            shutil.rmtree(temp_dir, ignore_errors=True)
                        except Exception:
                            pass
                    return
                
                if file_size > max_size:
                    await message.reply_text(
                        f"❌ <b>Файл слишком большой</b>\n\n"
                        f"Размер файла: {file_size / (1024 * 1024):.1f} MB\n"
                        f"Максимальный размер для Telegram: 50 MB\n\n"
                        f"Попробуйте скачать видео с более низким качеством или используйте другой способ.",
                        parse_mode=ParseMode.HTML,
                    )
                    # Удаляем временную директорию
                    temp_dir = result.get('temp_dir')
                    if temp_dir:
                        try:
                            import shutil
                            shutil.rmtree(temp_dir, ignore_errors=True)
                        except Exception:
                            pass
                    return
                
                # Логируем информацию о файле для отладки
                logger.info(f"[YouTube Send] Файл: {video_file.name}")
                logger.info(f"[YouTube Send] Размер: {file_size / (1024 * 1024):.2f} MB ({file_size} bytes)")
                logger.info(f"[YouTube Send] Расширение: {video_file.suffix}")
                logger.info(f"[YouTube Send] Полный путь: {video_file.absolute()}")
                
                # Проверяем кодек через ffprobe (если доступен) для диагностики
                # (используем локальные переменные, чтобы не перезаписать download_result)
                probe_video_codec = None
                probe_audio_codec = None
                try:
                    import subprocess
                    import json
                    # Получаем информацию о кодеках
                    probe_result = subprocess.run(
                        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=codec_name,codec_type', '-of', 'json', str(video_file)],
                        capture_output=True,
                        text=True,
                        timeout=10
                    )
                    if probe_result.returncode == 0:
                        probe_data = json.loads(probe_result.stdout)
                        if 'streams' in probe_data and len(probe_data['streams']) > 0:
                            probe_video_codec = probe_data['streams'][0].get('codec_name', 'unknown')
                    
                    # Получаем информацию об аудио кодеках
                    probe_result_audio = subprocess.run(
                        ['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=codec_name,codec_type', '-of', 'json', str(video_file)],
                        capture_output=True,
                        text=True,
                        timeout=10
                    )
                    if probe_result_audio.returncode == 0:
                        probe_audio = json.loads(probe_result_audio.stdout)
                        if 'streams' in probe_audio and len(probe_audio['streams']) > 0:
                            probe_audio_codec = probe_audio['streams'][0].get('codec_name', 'unknown')
                    
                    # Используем кодеки из download_result, если они есть, иначе из probe
                    final_video_codec = video_codec or probe_video_codec
                    final_audio_codec = audio_codec or probe_audio_codec
                    logger.info(f"Кодеки видео: {final_video_codec}, аудио: {final_audio_codec}")
                    
                    # Предупреждаем, если кодек не оптимален для Telegram
                    if final_video_codec and final_video_codec not in ['h264', 'avc1', 'libx264']:
                        logger.warning(f"Видео кодек {final_video_codec} может быть не оптимален для Telegram. Рекомендуется H.264.")
                except Exception as probe_exc:
                    logger.warning(f"Не удалось проверить кодеки через ffprobe: {probe_exc}")
                
                # Проверяем расширение файла - Telegram лучше всего работает с MP4
                file_ext = video_file.suffix.lower()
                if file_ext not in ['.mp4', '.mpeg4']:
                    logger.warning(f"Файл не в формате MP4: {file_ext}. Telegram может не воспроизвести его inline.")
                    await message.reply_text(
                        f"⚠️ <b>Внимание</b>\n\n"
                        f"Видео скачано в формате {file_ext.upper()}, который может не воспроизводиться inline в Telegram.\n"
                        f"Попробуйте открыть файл через меню (стрелочка вниз).",
                        parse_mode=ParseMode.HTML,
                    )
                
                # Отправляем видео
                # Упрощенный подход: открываем файл и передаем напрямую в InputFile
                # Упрощаем имя файла для избежания проблем с кодировкой
                safe_filename = f"video{file_ext}" if file_ext else "video.mp4"
                
                # Простой подход: открываем файл и передаем в InputFile
                # Это работает так же, как в примере бота
                video_input = InputFile(open(video_file, 'rb'), filename=safe_filename)
                logger.info(f"[YouTube Send] Файл открыт для отправки: {safe_filename}")
                
                # Подготавливаем thumbnail, если есть
                thumb_input = None
                if thumbnail_path and Path(thumbnail_path).exists():
                    try:
                        thumb_input = InputFile(str(thumbnail_path), filename='thumbnail.jpg')
                    except Exception as thumb_exc:
                        logger.warning(f"Не удалось подготовить превью: {thumb_exc}")
                
                # Подготавливаем параметры для reply_video
                video_params = {
                    'video': video_input,
                    'caption': media_caption,
                    'parse_mode': ParseMode.HTML,
                    'supports_streaming': True,
                }
                
                # Добавляем опциональные параметры, если они доступны
                if duration and duration > 0:
                    video_params['duration'] = int(duration)
                if width and height:
                    video_params['width'] = int(width)
                    video_params['height'] = int(height)
                if thumb_input:
                    video_params['thumbnail'] = thumb_input
                
                logger.info(f"[YouTube Send] Параметры отправки: duration={video_params.get('duration')}, "
                           f"width={video_params.get('width')}, height={video_params.get('height')}, "
                           f"supports_streaming={video_params.get('supports_streaming')}, "
                           f"has_thumbnail={thumb_input is not None}")
                logger.info(f"[YouTube Send] Имя файла в InputFile: {video_input.filename if hasattr(video_input, 'filename') else 'unknown'}")
                
                logger.info("[YouTube Send] Отправка видео в Telegram...")
                await message.reply_video(**video_params)
                logger.info("[YouTube Send] Видео успешно отправлено")
                
                await message.reply_text(
                    f"✅ <b>Готово!</b> Видео успешно скачано с YouTube.",
                    parse_mode=ParseMode.HTML,
                )
                await self._history.add_message(
                    str(chat_id), 
                    "assistant", 
                    f"[youtube] {title}"
                )
                
            except Exception as send_exc:
                logger.error(f"[YouTube Send] Ошибка отправки видео: {send_exc}")
                logger.exception("[YouTube Send] Детали ошибки отправки:")
                await message.reply_text(
                    f"❌ <b>Ошибка отправки</b>\n\n"
                    f"Не удалось отправить видео: {str(send_exc)}\n\n"
                    f"Проверьте логи для деталей.",
                    parse_mode=ParseMode.HTML,
                )
            
            # Удаляем временную директорию и файлы после отправки
            temp_dir = download_result.get('temp_dir')
            if temp_dir:
                try:
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    logger.info(f"Временная директория удалена: {temp_dir}")
                except Exception as cleanup_exc:
                    logger.warning(f"Не удалось удалить временную директорию: {cleanup_exc}")
            
        except Exception as exc:
            logger.exception("Ошибка при скачивании YouTube видео: {}", exc)
            await message.reply_text(
                f"❌ <b>Ошибка</b>\n\n"
                f"Не удалось скачать видео с YouTube:\n"
                f"{str(exc)}\n\n"
                f"Попробуйте позже или проверьте ссылку.",
                parse_mode=ParseMode.HTML,
            )

    async def _handle_weather_request(
        self,
        chat_id: int,
        message,
        city: str,
    ) -> None:
        """
        Обрабатывает запрос на получение прогноза погоды.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            city: Название города
        """
        if not self._weather:
            await message.reply_text("❌ Weather API недоступен. Проверьте настройки WEATHER_API_KEY.")
            return
        
        await message.reply_text(f"🌤️ Запрашиваю погоду для {city}...")
        
        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            
            # Проверяем, есть ли запрос на прогноз на несколько дней
            forecast_match = re.search(r'прогноз\s+на\s+(\d+)\s+дн', city.lower())
            days = 5
            if forecast_match:
                days = int(forecast_match.group(1))
                city = re.sub(r'прогноз\s+на\s+\d+\s+дн', '', city, flags=re.IGNORECASE).strip()
            
            # Получаем текущую погоду
            weather_data = await self._weather.get_current_weather(city)
            weather_message = self._weather.format_weather_message(weather_data)
            
            await message.reply_text(weather_message, parse_mode=ParseMode.HTML)
            
            # Если запрошен прогноз на несколько дней, получаем его
            if forecast_match or days > 1:
                forecast_data = await self._weather.get_forecast(city, days=days)
                forecast_message = self._weather.format_forecast_message(forecast_data, weather_data['city'])
                await message.reply_text(forecast_message, parse_mode=ParseMode.HTML)
            
            await self._history.add_message(str(chat_id), "assistant", f"[weather] {weather_data['city']}, {weather_data['temperature']}°C")
            
        except RuntimeError as exc:
            error_msg = str(exc)
            if "не найден" in error_msg.lower():
                await message.reply_text(
                    f"❌ Город '{city}' не найден.\n\n"
                    "Попробуйте указать город на английском языке или уточните название.\n"
                    "Например: Moscow, London, New York"
                )
            else:
                await message.reply_text(f"❌ {error_msg}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Weather request failed: {}", exc)
            error_msg = str(exc)
            if "quota" in error_msg.lower() or "limit" in error_msg.lower():
                user_message = (
                    "❌ Превышен лимит запросов к Weather API.\n\n"
                    "Попробуйте позже или проверьте настройки API."
                )
            else:
                user_message = f"❌ Не удалось получить погоду: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_suno_request(
        self,
        chat_id: int,
        message,
        prompt: str,
        audio_mode: str,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """
        Обрабатывает запрос на генерацию музыки через Suno.
        
        Args:
            chat_id: ID чата
            message: Объект сообщения Telegram
            prompt: Промпт для генерации музыки
            audio_mode: Режим генерации (suno_simple, suno_custom, suno_instrumental, suno_vocal)
            context: Контекст Telegram
        """
        if not self._suno:
            await message.reply_text("❌ Suno API недоступен. Проверьте настройки KIE_API_KEY.")
            return
        
        try:
            await message.chat.send_action(action=ChatAction.TYPING)
            
            # Определяем параметры в зависимости от режима
            custom_mode = audio_mode == "suno_custom"
            
            # Для Simple режима берем параметры из context
            if audio_mode == "suno_simple":
                selected_model = context.chat_data.get("suno_model", "V3_5")
                instrumental = context.chat_data.get("suno_instrumental", False)
                style = None
                title = None
                tags = None
                vocal_gender = None
                negative_tags = None
            elif audio_mode == "suno_custom":
                # Для Custom режима берем все параметры из context
                selected_model = context.chat_data.get("suno_custom_model", "V3_5")
                instrumental = False  # В Custom режиме instrumental не используется
                style = context.chat_data.get("suno_custom_style")  # Стили - отдельный параметр
                title = context.chat_data.get("suno_custom_title")
                tags = None  # Теги не используются в новой версии API
                vocal_gender = context.chat_data.get("suno_custom_vocal")
                negative_tags = context.chat_data.get("suno_custom_negative_tags")
            else:
                # Для других режимов используем старую логику
                instrumental = audio_mode == "suno_instrumental"
                selected_model = "V3_5"  # По умолчанию для старых режимов
                style = None
                title = None
                tags = None
                vocal_gender = None
                negative_tags = None
                
                # Старая логика извлечения параметров из промпта для custom_mode (если используется)
            if custom_mode:
                style_match = re.search(r'стиль[:\s]+([^\n]+)', prompt, re.IGNORECASE)
                title_match = re.search(r'название[:\s]+([^\n]+)', prompt, re.IGNORECASE)
                tags_match = re.search(r'теги[:\s]+([^\n]+)', prompt, re.IGNORECASE)
                
                if style_match:
                    style = style_match.group(1).strip()
                if title_match:
                    title = title_match.group(1).strip()
                if tags_match:
                    tags = tags_match.group(1).strip()
                
                # Убираем параметры из промпта
                prompt = re.sub(r'стиль[:\s]+[^\n]+\n?', '', prompt, flags=re.IGNORECASE)
                prompt = re.sub(r'название[:\s]+[^\n]+\n?', '', prompt, flags=re.IGNORECASE)
                prompt = re.sub(r'теги[:\s]+[^\n]+\n?', '', prompt, flags=re.IGNORECASE)
                prompt = prompt.strip()
            
            # Создаем задачу генерации
            task_id = await self._suno.generate_music(
                prompt=prompt,
                model=selected_model,
                custom_mode=custom_mode,
                instrumental=instrumental,
                style=style,
                title=title,
                tags=tags,
                vocal_gender=vocal_gender,
                negative_tags=negative_tags,
            )
            
            await message.reply_text(
                f"🎵 <b>Генерация музыки запущена</b>\n\n"
                f"Task ID: <code>{task_id}</code>\n\n"
                f"Ожидаю результат...",
                parse_mode=ParseMode.HTML,
            )
            
            # Ожидаем результат
            tracks = await self._suno.wait_for_result(task_id)
            
            if not tracks:
                await message.reply_text("❌ Не удалось получить результат генерации.")
                return
            
            # Отправляем каждый трек
            for idx, track in enumerate(tracks, 1):
                audio_url = track.get("audioUrl")
                image_url = track.get("imageUrl")
                track_title = track.get("title", f"Трек {idx}")
                duration = track.get("duration", 0)
                
                if audio_url:
                    caption = f"🎵 <b>{track_title}</b>"
                    if duration:
                        minutes = int(duration // 60)
                        seconds = int(duration % 60)
                        caption += f"\n⏱ Длительность: {minutes}:{seconds:02d}"
                    
                    # Отправляем обложку, если есть
                    if image_url:
                        try:
                            await message.reply_photo(image_url, caption=caption, parse_mode=ParseMode.HTML)
                        except Exception:
                            pass
                    
                    # Отправляем аудио - сначала скачиваем файл локально
                    try:
                        # Скачиваем аудио файл
                        async with httpx.AsyncClient(timeout=60) as client:
                            logger.info(f"Скачивание аудио: {audio_url}")
                            audio_response = await client.get(audio_url)
                            audio_response.raise_for_status()
                            
                            # Сохраняем во временный файл
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
                                tmp_path = Path(tmp_file.name)
                                tmp_path.write_bytes(audio_response.content)
                                logger.info(f"Аудио сохранено: {tmp_path}")
                            
                            try:
                                # Отправляем файл
                                await message.reply_audio(
                                    tmp_path,
                                    caption=caption,
                                    parse_mode=ParseMode.HTML,
                                    read_timeout=120,  # Увеличиваем таймаут для больших файлов
                                    write_timeout=120,
                                )
                                logger.info(f"Аудио отправлено: {track_title}")
                            finally:
                                # Удаляем временный файл
                                try:
                                    tmp_path.unlink()
                                except Exception:
                                    pass
                    except Exception as exc:
                        logger.exception("Ошибка отправки аудио: {}", exc)
                        await message.reply_text(
                            f"🎵 <b>{track_title}</b>\n\n"
                            f"<a href=\"{audio_url}\">Скачать аудио</a>",
                            parse_mode=ParseMode.HTML,
                        )
            
            await self._history.add_message(str(chat_id), "assistant", f"[suno] {len(tracks)} треков сгенерировано")
            
        except SunoTimeoutError as e:
            await message.reply_text(
                f"⏳ <b>Таймаут ожидания результата</b>\n\n"
                f"Task ID: <code>{e.task_id}</code>\n\n"
                f"Попробуйте проверить статус позже.",
                parse_mode=ParseMode.HTML,
            )
        except RuntimeError as exc:
            error_msg = str(exc)
            await message.reply_text(f"❌ {error_msg}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Suno request failed: {}", exc)
            error_msg = str(exc)
            if "quota" in error_msg.lower() or "limit" in error_msg.lower():
                user_message = (
                    "❌ Превышен лимит запросов к Suno API.\n\n"
                    "Попробуйте позже или проверьте настройки API."
                )
            else:
                user_message = f"❌ Не удалось сгенерировать музыку: {error_msg}"
            
            await message.reply_text(user_message)
            return

    async def _handle_menu_commands(
        self, message, user_message: str, context: ContextTypes.DEFAULT_TYPE
    ) -> bool:
        # Если пользователь вводит параметры (waiting_for установлен), не обрабатываем как команду меню
        audio_mode = context.chat_data.get("audio_mode")
        if audio_mode == "suno_upload_cover":
            waiting_for = context.chat_data.get("suno_upload_cover_waiting_for")
            if waiting_for:
                return False  # Не обрабатываем как команду меню, пусть обрабатывается в handle_message
        elif audio_mode == "suno_custom":
            waiting_for = context.chat_data.get("suno_custom_waiting_for")
            if waiting_for:
                return False  # Не обрабатываем как команду меню, пусть обрабатывается в handle_message
        
        normalized = user_message.strip().lower()
        video_mode = context.chat_data.get("video_mode")
        image_mode = context.chat_data.get("image_mode")

        if normalized == "изображения":
            context.chat_data["image_mode"] = None
            context.chat_data["image_model"] = "nano-banana"
            context.chat_data["last_menu"] = "image"  # Флаг для определения контекста меню
            context.chat_data.pop("media_group_data", None)
            context.chat_data.pop("prompt_mode", None)
            await message.reply_text(
                "Выбери модель для генерации изображений:",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "промпты":
            context.chat_data["prompt_mode"] = "menu"
            await message.reply_text(
                "Выбери действие в разделе промптов:",
                reply_markup=get_prompts_menu(),
            )
            return True

        if normalized == "видео":
            context.chat_data["video_mode"] = None
            context.chat_data["video_model"] = None
            context.chat_data["last_menu"] = "video"  # Флаг для определения контекста меню
            context.chat_data.pop("media_group_data", None)
            context.chat_data.pop("prompt_mode", None)
            await message.reply_text(
                "Выбери модель для генерации видео:",
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "поиск в интернете":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            await message.reply_text(
                "Выбери поисковую систему:",
                reply_markup=get_search_menu(),
            )
            return True

        if normalized == "погода" or normalized == "прогноз погоды":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            context.chat_data["weather_mode"] = True
            await message.reply_text(
                "🌤️ <b>Прогноз погоды</b>\n\n"
                "Напиши название города для получения прогноза погоды.\n\n"
                "Примеры:\n"
                "• Москва\n"
                "• London\n"
                "• New York\n"
                "• прогноз на 3 дня Москва\n\n"
                "Для выхода из режима погоды напиши \"Назад в меню\"",
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "посты в соцсетях":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            context.chat_data.pop("instagram_mode", None)
            context.chat_data.pop("telegram_mode", None)
            context.chat_data.pop("youtube_mode", None)
            await message.reply_text(
                "📱 <b>Скачивание постов из соцсетей</b>\n\n"
                "Выбери платформу:",
                parse_mode=ParseMode.HTML,
                reply_markup=get_social_media_menu(),
            )
            return True
        
        if normalized == "instagram":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            context.chat_data.pop("telegram_mode", None)
            context.chat_data.pop("youtube_mode", None)
            context.chat_data["instagram_mode"] = True
            await message.reply_text(
                "📷 <b>Скачивание контента из Instagram</b>\n\n"
                "Отправь ссылку на пост, Reels или профиль Instagram, и я скачаю медиа для тебя.\n\n"
                "Поддерживаются:\n"
                "• Посты (фото/видео/карусели)\n"
                "• Reels\n"
                "• IGTV\n"
                "• Фото профиля\n\n"
                "Примеры:\n"
                "• https://www.instagram.com/p/ABC123/\n"
                "• https://www.instagram.com/reel/XYZ456/\n"
                "• https://www.instagram.com/username/\n\n"
                "Для выхода из режима Instagram напиши \"Назад в меню\"",
                parse_mode=ParseMode.HTML,
            )
            return True
        
        if normalized == "telegram":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            context.chat_data.pop("instagram_mode", None)
            context.chat_data.pop("youtube_mode", None)
            context.chat_data["telegram_mode"] = True
            await message.reply_text(
                "💬 <b>Скачивание медиа из Telegram</b>\n\n"
                "Отправь ссылку на сообщение в Telegram, и я скачаю медиа для тебя.\n\n"
                "Поддерживаются:\n"
                "• Видео\n"
                "• Фото\n"
                "• Документы\n"
                "• Аудио\n"
                "• Голосовые сообщения\n"
                "• Видео-кружки\n\n"
                "Формат ссылок:\n"
                "• https://t.me/username/123 (публичные каналы/группы)\n"
                "• https://t.me/c/chat_id/message_id (приватные каналы/группы)\n\n"
                "<b>Важно:</b> Бот должен быть участником канала/группы, чтобы получить доступ к сообщению.\n\n"
                "Для выхода из режима Telegram напиши \"Назад в меню\"",
                parse_mode=ParseMode.HTML,
            )
            return True
        
        if normalized == "youtube" or normalized == "ютуб":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            context.chat_data.pop("instagram_mode", None)
            context.chat_data.pop("telegram_mode", None)
            context.chat_data["youtube_mode"] = True
            await message.reply_text(
                "📺 <b>Скачивание видео с YouTube</b>\n\n"
                "Отправь ссылку на YouTube видео, и я скачаю его для тебя.\n\n"
                "Поддерживаются:\n"
                "• Обычные видео\n"
                "• Shorts\n"
                "• Видео из плейлистов (отдельные видео)\n\n"
                "Примеры:\n"
                "• https://www.youtube.com/watch?v=VIDEO_ID\n"
                "• https://youtu.be/VIDEO_ID\n"
                "• https://www.youtube.com/shorts/VIDEO_ID\n\n"
                "<b>Примечание:</b> Плейлисты целиком пока не поддерживаются. Отправьте ссылку на отдельное видео.\n\n"
                "Для выхода из режима YouTube напиши \"Назад в меню\"",
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "аудио":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            context.chat_data.pop("audio_mode", None)
            await message.reply_text(
                "🎵 <b>Генерация аудио</b>\n\n"
                "Выбери сервис для генерации музыки:",
                reply_markup=get_audio_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "suno":
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            context.chat_data.pop("search_mode", None)
            # Очищаем параметры Suno (Simple)
            context.chat_data.pop("suno_model", None)
            context.chat_data.pop("suno_instrumental", None)
            context.chat_data.pop("suno_in_model_selection", None)
            # Очищаем параметры Suno (Custom)
            context.chat_data.pop("suno_custom_model", None)
            context.chat_data.pop("suno_custom_text", None)
            context.chat_data.pop("suno_custom_title", None)
            context.chat_data.pop("suno_custom_style", None)
            context.chat_data.pop("suno_custom_vocal", None)
            context.chat_data.pop("suno_custom_negative_tags", None)
            context.chat_data.pop("suno_custom_waiting_for", None)
            context.chat_data.pop("suno_in_vocal_selection", None)
            await message.reply_text(
                "🎵 <b>Suno - Генерация музыки</b>\n\n"
                "Выбери режим генерации:",
                reply_markup=get_suno_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "simple":
            context.chat_data["audio_mode"] = "suno_simple"
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            # Инициализируем параметры Simple режима
            context.chat_data["suno_model"] = None
            context.chat_data["suno_instrumental"] = False
            context.chat_data.pop("suno_in_model_selection", None)
            
            await message.reply_text(
                "🎵 <b>Suno - Simple режим</b>\n\n"
                "Опишите, о чем должна быть ваша песня, ее музыкальный стиль (pop, rock, hip-hop, R&B, techno и т.д.), на каком языке необходимо сгенерировать текст. Нажмите кнопку «Instrumental» под этим сообщением, если вы хотите получить только инструментальный трек без слов.",
                reply_markup=get_suno_simple_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "custom":
            context.chat_data["audio_mode"] = "suno_custom"
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            # Инициализируем параметры Custom режима
            context.chat_data["suno_custom_model"] = None
            context.chat_data["suno_custom_text"] = None
            context.chat_data["suno_custom_title"] = None
            context.chat_data["suno_custom_style"] = None
            context.chat_data["suno_custom_vocal"] = None
            context.chat_data["suno_custom_negative_tags"] = None
            context.chat_data["suno_custom_waiting_for"] = None
            context.chat_data.pop("suno_in_model_selection", None)
            
            await message.reply_text(
                "🎵 <b>Suno - Custom режим</b>\n\n"
                "Выберите модель Suno для генерации, добавьте свой текст песни, укажите музыкальные стили, выберите вокал (мужской или женский) и название песни. Вы также можете отдельно указать, какие стили Suno нужно будет исключить из генерации.\n\n"
                "<b>Модели:</b>\n"
                "V3_5\n"
                "V4\n"
                "V4_5\n"
                "V4_5PLUS\n"
                "V5",
                reply_markup=get_suno_custom_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "upload and cover":
            context.chat_data["audio_mode"] = "suno_upload_cover"
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            # Инициализируем параметры Upload And Cover режима
            context.chat_data["suno_upload_cover_model"] = None
            context.chat_data["suno_upload_cover_style"] = None
            context.chat_data["suno_upload_cover_title"] = None
            context.chat_data["suno_upload_cover_vocal"] = None
            context.chat_data["suno_upload_cover_instrumental"] = False
            context.chat_data["suno_upload_cover_text"] = None
            context.chat_data["suno_upload_cover_negative_tags"] = None
            context.chat_data["suno_upload_cover_waiting_for"] = None
            context.chat_data["suno_upload_cover_audio_url"] = None
            context.chat_data["suno_upload_cover_step"] = 1  # Начинаем с шага 1
            context.chat_data.pop("suno_in_model_selection", None)
            
            await message.reply_text(
                "🎵 <b>Suno - Upload And Cover Audio</b>\n\n"
                "Я помогу вам создать кавер трека пошагово. Для этого нужно настроить следующие параметры:\n\n"
                "<b>Обязательные параметры:</b>\n"
                "1️⃣ <b>Аудио файл</b> - загрузите аудио файл (не более 8 минут)\n"
                "2️⃣ <b>Модель</b> - выберите модель (V3_5, V4, V4_5, V4_5PLUS, V5)\n"
                "3️⃣ <b>Стили</b> - укажите музыкальные стили (например: Jazz, Rock, Pop)\n"
                "4️⃣ <b>Название</b> - введите название кавера\n"
                "5️⃣ <b>Текст или Instrumental</b> - либо введите текст песни, либо выберите инструментальную версию\n\n"
                "<b>Необязательные параметры:</b>\n"
                "• <b>Вокал</b> - выберите мужской или женский вокал\n"
                "• <b>Исключить стили</b> - укажите стили, которые нужно исключить\n\n"
                "Я буду вести вас по шагам и подсказывать, что нужно сделать дальше. Начнем! 🚀\n\n"
                "<b>Шаг 1: Загрузите аудио файл</b>\n"
                "Отправьте аудио файл (не более 8 минут).",
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "выбрать модель":
            # Устанавливаем флаг, что мы в меню выбора модели
            context.chat_data["suno_in_model_selection"] = True
            # Показываем меню выбора модели
            audio_mode = context.chat_data.get("audio_mode")
            await message.reply_text(
                "🎵 <b>Выбор модели Suno</b>\n\n"
                "Выберите модель для генерации:",
                reply_markup=get_suno_model_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "текст":
            # Устанавливаем режим ожидания текста песни
            audio_mode = context.chat_data.get("audio_mode")
            if audio_mode == "suno_custom":
                context.chat_data["suno_custom_waiting_for"] = "text"
                await message.reply_text(
                    "📝 <b>Введите текст песни</b>\n\n"
                    "Напишите текст песни, который будет использован для генерации.",
                    reply_markup=get_suno_custom_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            elif audio_mode == "suno_upload_cover":
                context.chat_data["suno_upload_cover_waiting_for"] = "text"
                await message.reply_text(
                    "📝 <b>Введите текст песни</b>\n\n"
                    "Напишите текст песни для кавера (если не выбран instrumental режим).",
                    reply_markup=get_suno_upload_cover_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True

        if normalized == "название":
            # Устанавливаем режим ожидания названия
            audio_mode = context.chat_data.get("audio_mode")
            if audio_mode == "suno_custom":
                context.chat_data["suno_custom_waiting_for"] = "title"
                await message.reply_text(
                    "📝 <b>Введите название песни</b>\n\n"
                    "Напишите название для вашего трека.",
                    reply_markup=get_suno_custom_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            elif audio_mode == "suno_upload_cover":
                context.chat_data["suno_upload_cover_waiting_for"] = "title"
                await message.reply_text(
                    "📝 <b>Введите название кавера</b>\n\n"
                    "Напишите название для вашего кавера.",
                    reply_markup=get_suno_upload_cover_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True

        if normalized == "вокал":
            # Показываем меню выбора вокала
            audio_mode = context.chat_data.get("audio_mode")
            if audio_mode == "suno_custom":
                context.chat_data["suno_in_vocal_selection"] = True
                await message.reply_text(
                    "🎤 <b>Выбор вокала</b>\n\n"
                    "Выберите тип вокала:",
                    reply_markup=get_suno_vocal_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            elif audio_mode == "suno_upload_cover":
                context.chat_data["suno_in_vocal_selection"] = True
                await message.reply_text(
                    "🎤 <b>Выбор вокала</b>\n\n"
                    "Выберите тип вокала для кавера:",
                    reply_markup=get_suno_vocal_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True

        if normalized in ["мужской", "женский"]:
            # Обработка выбора вокала
            audio_mode = context.chat_data.get("audio_mode")
            vocal_map = {
                "мужской": "m",
                "женский": "f",
            }
            selected_vocal = vocal_map[normalized]
            context.chat_data.pop("suno_in_vocal_selection", None)
            vocal_text = "Мужской" if selected_vocal == "m" else "Женский"
            
            if audio_mode == "suno_custom":
                context.chat_data["suno_custom_vocal"] = selected_vocal
                await message.reply_text(
                    f"✅ Вокал выбран: <b>{vocal_text}</b>\n\n"
                    "Продолжите настройку параметров.",
                    reply_markup=get_suno_custom_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            elif audio_mode == "suno_upload_cover":
                context.chat_data["suno_upload_cover_vocal"] = selected_vocal
                context.chat_data.pop("suno_upload_cover_optional_shown", None)  # Сбрасываем флаг, чтобы показать обновленное состояние
                await message.reply_text(
                    f"✅ Вокал выбран: <b>{vocal_text}</b>\n\n"
                    "Продолжите настройку параметров.",
                    reply_markup=get_suno_upload_cover_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True

        if normalized == "стили":
            # Устанавливаем режим ожидания стилей
            audio_mode = context.chat_data.get("audio_mode")
            if audio_mode == "suno_custom":
                context.chat_data["suno_custom_waiting_for"] = "style"
                await message.reply_text(
                    "📝 <b>Введите музыкальные стили</b>\n\n"
                    "Напишите стили музыки (например: Jazz, Classical, Electronic, Pop, Rock, Hip-hop).",
                    reply_markup=get_suno_custom_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            elif audio_mode == "suno_upload_cover":
                context.chat_data["suno_upload_cover_waiting_for"] = "style"
                await message.reply_text(
                    "📝 <b>Введите музыкальные стили</b>\n\n"
                    "Напишите стили музыки для кавера (например: Jazz, Classical, Electronic, Pop, Rock, Hip-hop).",
                    reply_markup=get_suno_upload_cover_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True

        if normalized == "исключить стили":
            # Устанавливаем режим ожидания исключаемых стилей
            audio_mode = context.chat_data.get("audio_mode")
            if audio_mode == "suno_custom":
                context.chat_data["suno_custom_waiting_for"] = "negative_tags"
                await message.reply_text(
                    "📝 <b>Введите стили для исключения</b>\n\n"
                    "Напишите стили, которые нужно исключить из генерации (например: Heavy Metal, Upbeat Drums).",
                    reply_markup=get_suno_custom_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            elif audio_mode == "suno_upload_cover":
                context.chat_data["suno_upload_cover_waiting_for"] = "negative_tags"
                context.chat_data.pop("suno_upload_cover_optional_shown", None)  # Сбрасываем флаг, чтобы показать обновленное состояние
                await message.reply_text(
                    "📝 <b>Введите стили для исключения</b>\n\n"
                    "Напишите стили, которые нужно исключить из генерации кавера (например: Heavy Metal, Upbeat Drums).",
                    reply_markup=get_suno_upload_cover_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True

        if normalized in ["v3_5", "v4", "v4_5", "v4_5plus", "v5"]:
            # Обработка выбора модели
            model_map = {
                "v3_5": "V3_5",
                "v4": "V4",
                "v4_5": "V4_5",
                "v4_5plus": "V4_5PLUS",
                "v5": "V5",
            }
            selected_model = model_map[normalized]
            context.chat_data.pop("suno_in_model_selection", None)  # Убираем флаг меню выбора модели
            
            # Определяем, для какого режима выбирается модель
            audio_mode = context.chat_data.get("audio_mode")
            if audio_mode == "suno_custom":
                context.chat_data["suno_custom_model"] = selected_model
                await message.reply_text(
                    f"✅ Модель выбрана: <b>{selected_model}</b>\n\n"
                    "Продолжите настройку параметров.",
                    reply_markup=get_suno_custom_menu(),
                    parse_mode=ParseMode.HTML,
                )
            elif audio_mode == "suno_upload_cover":
                context.chat_data["suno_upload_cover_model"] = selected_model
                await message.reply_text(
                    f"✅ Модель выбрана: <b>{selected_model}</b>\n\n"
                    "Продолжите настройку параметров.",
                    reply_markup=get_suno_upload_cover_menu(),
                    parse_mode=ParseMode.HTML,
                )
            else:
                # Для Simple режима
                context.chat_data["suno_model"] = selected_model
                await message.reply_text(
                    f"✅ Модель выбрана: <b>{selected_model}</b>\n\n"
                    "Теперь опишите, какую музыку нужно создать.",
                    reply_markup=get_suno_simple_menu(),
                    parse_mode=ParseMode.HTML,
                )
            return True

        if normalized == "instrumental":
            # Переключаем флаг instrumental
            audio_mode = context.chat_data.get("audio_mode")
            if audio_mode == "suno_simple":
                current_instrumental = context.chat_data.get("suno_instrumental", False)
                context.chat_data["suno_instrumental"] = not current_instrumental
                new_status = "включен" if not current_instrumental else "выключен"
                await message.reply_text(
                    f"✅ Инструментальный режим <b>{new_status}</b>\n\n"
                    "Теперь опишите, какую музыку нужно создать.",
                    reply_markup=get_suno_simple_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            elif audio_mode == "suno_upload_cover":
                current_instrumental = context.chat_data.get("suno_upload_cover_instrumental", False)
                context.chat_data["suno_upload_cover_instrumental"] = not current_instrumental
                new_status = "включен" if not current_instrumental else "выключен"
                await message.reply_text(
                    f"✅ Инструментальный режим <b>{new_status}</b>\n\n"
                    "Продолжите настройку параметров.",
                    reply_markup=get_suno_upload_cover_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "назад к аудио":
            context.chat_data.pop("audio_mode", None)
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            # Очищаем параметры Suno (Simple)
            context.chat_data.pop("suno_model", None)
            context.chat_data.pop("suno_instrumental", None)
            context.chat_data.pop("suno_in_model_selection", None)
            # Очищаем параметры Suno (Custom)
            context.chat_data.pop("suno_custom_model", None)
            context.chat_data.pop("suno_custom_text", None)
            context.chat_data.pop("suno_custom_title", None)
            context.chat_data.pop("suno_custom_vocal", None)
            context.chat_data.pop("suno_custom_negative_tags", None)
            context.chat_data.pop("suno_custom_waiting_for", None)
            context.chat_data.pop("suno_in_vocal_selection", None)
            await message.reply_text(
                "🎵 <b>Генерация аудио</b>\n\n"
                "Выбери сервис для генерации музыки:",
                reply_markup=get_audio_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "вернуться назад":
            # Проверяем, находимся ли мы в режиме Gemini 3 Pro или Nana Banana Pro
            gemini_mode = context.chat_data.get("gemini_mode")
            if gemini_mode == "gemini3_pro":
                context.chat_data.pop("gemini_mode", None)
                context.chat_data.pop("gemini3_pro_pending_images", None)
                context.chat_data.pop("gemini3_pro_pending_videos", None)
                context.chat_data.pop("gemini3_pro_pending_audio", None)
                await message.reply_text(
                    "🤖 <b>Gemini-3-PRO + Nana Banana PRO</b>\n\n"
                    "Выбери модель:",
                    reply_markup=get_gemini_nana_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            
            # Проверяем, находимся ли мы в режиме Nana Banana Pro
            image_mode = context.chat_data.get("image_mode")
            if image_mode == "nana_banana_pro":
                context.chat_data.pop("image_mode", None)
                context.chat_data.pop("image_model", None)
                context.chat_data.pop("nana_banana_pro_pending_images", None)
                await message.reply_text(
                    "🤖 <b>Gemini-3-PRO + Nana Banana PRO</b>\n\n"
                    "Выбери модель:",
                    reply_markup=get_gemini_nana_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            
            # Проверяем, находимся ли мы в режиме Nana Banana (Simple)
            if image_mode in ["nano_text", "nano_image"]:
                context.chat_data.pop("image_mode", None)
                context.chat_data.pop("image_model", None)
                await message.reply_text(
                    "🎨 <b>Изображения</b>\n\n"
                    "Выбери модель для генерации изображений:",
                    reply_markup=get_image_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True
            
            audio_mode = context.chat_data.get("audio_mode")
            
            # Если мы в Simple режиме
            if audio_mode == "suno_simple":
                # Если мы в меню выбора модели, возвращаемся к Simple меню
                if context.chat_data.get("suno_in_model_selection"):
                    context.chat_data.pop("suno_in_model_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Simple режим</b>\n\n"
                        "Опишите, о чем должна быть ваша песня, ее музыкальный стиль (pop, rock, hip-hop, R&B, techno и т.д.), на каком языке необходимо сгенерировать текст. Нажмите кнопку «Instrumental» под этим сообщением, если вы хотите получить только инструментальный трек без слов.",
                        reply_markup=get_suno_simple_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    # Возвращаемся к меню Suno
                    context.chat_data.pop("audio_mode", None)
                    context.chat_data.pop("suno_model", None)
                    context.chat_data.pop("suno_instrumental", None)
                    context.chat_data.pop("suno_in_model_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Генерация музыки</b>\n\n"
                        "Выбери режим генерации:",
                        reply_markup=get_suno_menu(),
                        parse_mode=ParseMode.HTML,
                    )
            # Если мы в Custom режиме
            elif audio_mode == "suno_custom":
                # Если мы в меню выбора модели, возвращаемся к Custom меню
                if context.chat_data.get("suno_in_model_selection"):
                    context.chat_data.pop("suno_in_model_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Custom режим</b>\n\n"
                        "Выберите модель Suno для генерации, добавьте свой текст песни, укажите музыкальные стили, выберите вокал (мужской или женский) и название песни. Вы также можете отдельно указать, какие стили Suno нужно будет исключить из генерации.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                # Если мы в меню выбора вокала, возвращаемся к Custom меню
                elif context.chat_data.get("suno_in_vocal_selection"):
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Custom режим</b>\n\n"
                        "Выберите модель Suno для генерации, добавьте свой текст песни, укажите музыкальные стили, выберите вокал (мужской или женский) и название песни. Вы также можете отдельно указать, какие стили Suno нужно будет исключить из генерации.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    # Возвращаемся к меню Suno
                    context.chat_data.pop("audio_mode", None)
                    context.chat_data.pop("suno_custom_model", None)
                    context.chat_data.pop("suno_custom_text", None)
                    context.chat_data.pop("suno_custom_title", None)
                    context.chat_data.pop("suno_custom_style", None)
                    context.chat_data.pop("suno_custom_vocal", None)
                    context.chat_data.pop("suno_custom_negative_tags", None)
                    context.chat_data.pop("suno_custom_waiting_for", None)
                    context.chat_data.pop("suno_in_model_selection", None)
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Генерация музыки</b>\n\n"
                        "Выбери режим генерации:",
                        reply_markup=get_suno_menu(),
                        parse_mode=ParseMode.HTML,
                    )
            # Если мы в Upload And Cover режиме
            elif audio_mode == "suno_upload_cover":
                # Если мы в меню выбора модели, возвращаемся к Upload And Cover меню
                if context.chat_data.get("suno_in_model_selection"):
                    context.chat_data.pop("suno_in_model_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Upload And Cover Audio</b>\n\n"
                        "Загрузите аудио файл (не более 8 минут) и настройте параметры для создания кавера.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                # Если мы в меню выбора вокала, возвращаемся к Upload And Cover меню
                elif context.chat_data.get("suno_in_vocal_selection"):
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Upload And Cover Audio</b>\n\n"
                        "Загрузите аудио файл (не более 8 минут) и настройте параметры для создания кавера.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    # Возвращаемся к меню Suno
                    context.chat_data.pop("audio_mode", None)
                    context.chat_data.pop("suno_upload_cover_model", None)
                    context.chat_data.pop("suno_upload_cover_style", None)
                    context.chat_data.pop("suno_upload_cover_title", None)
                    context.chat_data.pop("suno_upload_cover_vocal", None)
                    context.chat_data.pop("suno_upload_cover_instrumental", None)
                    context.chat_data.pop("suno_upload_cover_text", None)
                    context.chat_data.pop("suno_upload_cover_negative_tags", None)
                    context.chat_data.pop("suno_upload_cover_waiting_for", None)
                    context.chat_data.pop("suno_upload_cover_audio_url", None)
                    context.chat_data.pop("suno_in_model_selection", None)
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Генерация музыки</b>\n\n"
                        "Выбери режим генерации:",
                        reply_markup=get_suno_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                return True
            # Если мы в Custom режиме
            elif context.chat_data.get("audio_mode") == "suno_custom":
                # Если мы в меню выбора модели, возвращаемся к Custom меню
                if context.chat_data.get("suno_in_model_selection"):
                    context.chat_data.pop("suno_in_model_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Custom режим</b>\n\n"
                        "Выберите модель Suno для генерации, добавьте свой текст песни, укажите музыкальные стили, выберите вокал (мужской или женский) и название песни. Вы также можете отдельно указать, какие стили Suno нужно будет исключить из генерации.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                # Если мы в меню выбора вокала, возвращаемся к Custom меню
                elif context.chat_data.get("suno_in_vocal_selection"):
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Custom режим</b>\n\n"
                        "Выберите модель Suno для генерации, добавьте свой текст песни, укажите музыкальные стили, выберите вокал (мужской или женский) и название песни. Вы также можете отдельно указать, какие стили Suno нужно будет исключить из генерации.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                # Если мы в режиме ожидания ввода, сбрасываем его и возвращаемся к Custom меню
                elif context.chat_data.get("suno_custom_waiting_for"):
                    context.chat_data.pop("suno_custom_waiting_for", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Custom режим</b>\n\n"
                        "Выберите модель Suno для генерации, добавьте свой текст песни, укажите музыкальные стили, выберите вокал (мужской или женский) и название песни. Вы также можете отдельно указать, какие стили Suno нужно будет исключить из генерации.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_custom_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    # Возвращаемся к меню Suno
                    context.chat_data.pop("audio_mode", None)
                    context.chat_data.pop("suno_custom_model", None)
                    context.chat_data.pop("suno_custom_text", None)
                    context.chat_data.pop("suno_custom_title", None)
                    context.chat_data.pop("suno_custom_style", None)
                    context.chat_data.pop("suno_custom_vocal", None)
                    context.chat_data.pop("suno_custom_negative_tags", None)
                    context.chat_data.pop("suno_custom_waiting_for", None)
                    context.chat_data.pop("suno_in_model_selection", None)
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Генерация музыки</b>\n\n"
                        "Выбери режим генерации:",
                        reply_markup=get_suno_menu(),
                        parse_mode=ParseMode.HTML,
                    )
            # Если мы в Upload And Cover режиме
            elif audio_mode == "suno_upload_cover":
                # Если мы в меню выбора модели, возвращаемся к Upload And Cover меню
                if context.chat_data.get("suno_in_model_selection"):
                    context.chat_data.pop("suno_in_model_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Upload And Cover Audio</b>\n\n"
                        "Загрузите аудио файл (не более 8 минут) и настройте параметры для создания кавера.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                # Если мы в меню выбора вокала, возвращаемся к Upload And Cover меню
                elif context.chat_data.get("suno_in_vocal_selection"):
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Upload And Cover Audio</b>\n\n"
                        "Загрузите аудио файл (не более 8 минут) и настройте параметры для создания кавера.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                # Если мы в режиме ожидания ввода, сбрасываем его и возвращаемся к Upload And Cover меню
                elif context.chat_data.get("suno_upload_cover_waiting_for"):
                    context.chat_data.pop("suno_upload_cover_waiting_for", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Upload And Cover Audio</b>\n\n"
                        "Загрузите аудио файл (не более 8 минут) и настройте параметры для создания кавера.\n\n"
                        "<b>Модели:</b>\n"
                        "V3_5\n"
                        "V4\n"
                        "V4_5\n"
                        "V4_5PLUS\n"
                        "V5",
                        reply_markup=get_suno_upload_cover_menu(),
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    # Возвращаемся к меню Suno
                    context.chat_data.pop("audio_mode", None)
                    context.chat_data.pop("suno_upload_cover_model", None)
                    context.chat_data.pop("suno_upload_cover_style", None)
                    context.chat_data.pop("suno_upload_cover_title", None)
                    context.chat_data.pop("suno_upload_cover_vocal", None)
                    context.chat_data.pop("suno_upload_cover_instrumental", None)
                    context.chat_data.pop("suno_upload_cover_text", None)
                    context.chat_data.pop("suno_upload_cover_negative_tags", None)
                    context.chat_data.pop("suno_upload_cover_waiting_for", None)
                    context.chat_data.pop("suno_upload_cover_audio_url", None)
                    context.chat_data.pop("suno_in_model_selection", None)
                    context.chat_data.pop("suno_in_vocal_selection", None)
                    await message.reply_text(
                        "🎵 <b>Suno - Генерация музыки</b>\n\n"
                        "Выбери режим генерации:",
                        reply_markup=get_suno_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "поиск google":
            if not self._google_search:
                await message.reply_text(
                    "❌ Google Search API недоступен. Проверьте GOOGLE_API_KEY и GOOGLE_SEARCH_ENGINE_ID в настройках.",
                    reply_markup=get_search_menu(),
                )
                return True
            context.chat_data["search_mode"] = True
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("video_mode", None)
            context.chat_data.pop("prompt_mode", None)
            await message.reply_text(
                "🔍 <b>Поиск Google</b>\n\n"
                "Напиши свой поисковый запрос, и я найду для тебя релевантные результаты.\n\n"
                "Примеры запросов:\n"
                "• новости о искусственном интеллекте\n"
                "• лучшие рестораны в Москве\n"
                "• как работает ChatGPT",
                parse_mode=ParseMode.HTML,
                reply_markup=get_search_menu(),
            )
            return True

        if normalized in {"назад", "назад в меню", "главное меню"}:
            context.chat_data["image_mode"] = None
            context.chat_data["image_model"] = "nano-banana"
            context.chat_data["video_mode"] = None
            context.chat_data["video_model"] = None
            context.chat_data.pop("media_group_data", None)
            context.chat_data.pop("prompt_mode", None)
            await message.reply_text(
                "Возвращаю в главное меню.",
                reply_markup=get_main_menu(),
            )
            return True

        # Навигация по подменю изображений
        if normalized == "назад к изображениям":
            # Проверяем, находимся ли мы в режиме Ideogram
            ideogram_mode = context.chat_data.get("ideogram_mode")
            if ideogram_mode:
                context.chat_data.pop("ideogram_mode", None)
                context.chat_data.pop("ideogram_params", None)
                await message.reply_text(
                    "🎨 <b>Ideogram V3</b>\n\n"
                    "Выбери режим генерации:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_ideogram_menu(),
                )
                return True
            context.chat_data["image_mode"] = None
            context.chat_data["image_model"] = "nano-banana"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Выбери модель для генерации изображений:",
                reply_markup=get_image_menu(),
            )
            return True

        # Навигация по подменю Gemini-3-PRO + Nana Banana PRO
        if normalized == "назад в меню":
            # Проверяем, находимся ли мы в режиме Gemini 3 Pro или Nana Banana Pro
            gemini_mode = context.chat_data.get("gemini_mode")
            image_mode = context.chat_data.get("image_mode")
            if gemini_mode == "gemini3_pro" or image_mode == "nana_banana_pro":
                context.chat_data.pop("gemini_mode", None)
                context.chat_data.pop("image_mode", None)
                context.chat_data.pop("image_model", None)
                context.chat_data.pop("gemini3_pro_pending_images", None)
                context.chat_data.pop("gemini3_pro_pending_videos", None)
                context.chat_data.pop("gemini3_pro_pending_audio", None)
                context.chat_data.pop("nana_banana_pro_pending_images", None)
                await message.reply_text(
                    "🤖 <b>Gemini-3-PRO + Nana Banana PRO</b>\n\n"
                    "Выбери модель:",
                    reply_markup=get_gemini_nana_menu(),
                    parse_mode=ParseMode.HTML,
                )
                return True

        if normalized == "nana banana (simple)":
            # Убираем внутреннее меню, сразу запускаем функционал старой Nana Banana
            # Пользователь может выбрать text-to-image или image-to-image через промпт
            context.chat_data["image_mode"] = "nano_text"
            context.chat_data["image_model"] = "nano-banana"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "🎨 <b>Nana Banana (Simple)</b>\n\n"
                "Опиши словами, какое изображение нужно сгенерировать.\n\n"
                "Можно также добавить изображение для использования в качестве референса (image-to-image).",
                reply_markup=get_image_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "gemini-3-pro + nana banana pro":
            await message.reply_text(
                "🤖 <b>Gemini-3-PRO + Nana Banana PRO</b>\n\n"
                "Выбери модель:",
                reply_markup=get_gemini_nana_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "gemini-3-pro":
            # Очищаем режим Nana Banana Pro и Yandex GPT, чтобы запросы шли в Gemini 3 Pro
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("image_model", None)
            context.chat_data.pop("yandex_mode", None)
            context.chat_data.pop("nana_banana_pro_pending_images", None)
            # Устанавливаем режим Gemini 3 Pro
            context.chat_data["gemini_mode"] = "gemini3_pro"
            context.chat_data.pop("media_group_data", None)
            context.chat_data.pop("gemini3_pro_pending_images", None)
            context.chat_data.pop("gemini3_pro_pending_videos", None)
            context.chat_data.pop("gemini3_pro_pending_audio", None)
            await message.reply_text(
                "🤖 <b>Gemini 3 Pro</b>\n\n"
                "Отправь текстовый запрос. Модель поддерживает мультимодальность:\n\n"
                "• <b>Текст</b> - основной промпт (обязательно)\n"
                "• <b>Изображения</b> - до 10 изображений (каждое до 7MB)\n"
                "• <b>Видео</b> - до 10 видео (каждое до 45 минут)\n"
                "• <b>Аудио</b> - до 1 аудио файла (до 8.4 часов)\n\n"
                "📄 <b>Чтение веб-страниц:</b>\n"
                "Можешь включить URL статьи в промпт - бот автоматически скачает и прочитает её.\n"
                "Пример: Изучи эту статью https://example.com/article и сделай краткое резюме\n\n"
                "⚠️ <b>Важно:</b> Модель не имеет доступа к интернету.\n"
                "• Для медиа из Telegram - отправляй файлы напрямую\n"
                "• Для URL медиа - используй прямые ссылки на файлы\n"
                "• URL веб-страниц в промпте автоматически читаются\n"
                "• Небольшие файлы (меньше 1MB) автоматически скачиваются\n\n"
                "Можно отправить медиа вместе с текстом или отдельными сообщениями.",
                reply_markup=get_gemini_nana_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "yandex gpt":
            # Очищаем другие режимы
            context.chat_data.pop("gemini_mode", None)
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("image_model", None)
            context.chat_data.pop("nana_banana_pro_pending_images", None)
            context.chat_data.pop("gemini3_pro_pending_images", None)
            context.chat_data.pop("gemini3_pro_pending_videos", None)
            context.chat_data.pop("gemini3_pro_pending_audio", None)
            # Устанавливаем режим Yandex GPT
            context.chat_data["yandex_mode"] = "yandex_gpt"
            if not self._yandex_gpt:
                await message.reply_text(
                    "❌ <b>Yandex GPT недоступен</b>\n\n"
                    "Проверьте настройки YANDEX_API_KEY и YANDEX_FOLDER_ID в файле .env",
                    parse_mode=ParseMode.HTML,
                )
                return True
            await message.reply_text(
                "🤖 <b>Yandex GPT</b>\n\n"
                "Отправь текстовый запрос, и я отвечу через Yandex GPT.\n\n"
                "Модель поддерживает:\n"
                "• Текстовые запросы\n"
                "• Диалоги с контекстом\n"
                "• Различные задачи: ответы на вопросы, анализ текста, генерация контента и т.д.",
                parse_mode=ParseMode.HTML,
                reply_markup=get_main_menu(),
            )
            return True

        if normalized == "nana banana pro":
            # Очищаем режим Gemini 3 Pro, чтобы запросы шли в Nana Banana Pro
            context.chat_data.pop("gemini_mode", None)
            context.chat_data.pop("yandex_mode", None)
            context.chat_data.pop("gemini3_pro_pending_images", None)
            context.chat_data.pop("gemini3_pro_pending_videos", None)
            context.chat_data.pop("gemini3_pro_pending_audio", None)
            # Устанавливаем режим Nana Banana Pro
            context.chat_data["image_mode"] = "nana_banana_pro"
            context.chat_data["image_model"] = "nano-banana-pro"
            context.chat_data.pop("media_group_data", None)
            context.chat_data.pop("nana_banana_pro_aspect_ratio", None)
            context.chat_data.pop("nana_banana_pro_resolution", None)
            context.chat_data.pop("nana_banana_pro_output_format", None)
            # Очищаем сохраненные изображения при смене режима
            context.chat_data.pop("nana_banana_pro_pending_images", None)
            await message.reply_text(
                "🎨 <b>Nana Banana Pro</b>\n\n"
                "Опиши словами, какое изображение нужно сгенерировать.\n\n"
                "<b>Доступные параметры:</b>\n"
                "• Соотношение сторон: 1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9\n"
                "• Разрешение: 1K, 2K, 4K\n"
                "• Формат: png, jpg\n\n"
                "Можно также добавить изображения для использования в качестве референса (до 8 изображений).",
                reply_markup=get_gemini_nana_menu(),
                parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "gpt image 1":
            await message.reply_text(
                "Выбери режим генерации GPT Image 1:",
                reply_markup=get_gpt_image_menu(),
            )
            return True

        if normalized == "qwen image":
            await message.reply_text(
                "Выбери режим генерации Qwen Image:",
                reply_markup=get_qwen_image_menu(),
            )
            return True

        if normalized == "flux":
            await message.reply_text(
                "Выбери модель Flux:",
                reply_markup=get_flux_menu(),
            )
            return True

        # Навигация по подменю видео
        if normalized == "назад к видео":
            context.chat_data["video_mode"] = None
            context.chat_data["video_model"] = None
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Выбери модель для генерации видео:",
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "veo 3.1" or normalized == "veo":
            await message.reply_text(
                "Выбери режим генерации Veo 3.1:",
                reply_markup=get_veo_menu(),
            )
            return True

        if normalized == "sora2" or normalized == "sora 2":
            await message.reply_text(
                "Выбери режим генерации Sora 2:",
                reply_markup=get_sora2_menu(),
            )
            return True

        if normalized == "kling 2.5 turbo" or normalized == "kling":
            await message.reply_text(
                "Выбери режим генерации Kling 2.5 Turbo:",
                reply_markup=get_kling_menu(),
            )
            return True

        if normalized == "wan 2.5" or normalized == "wan":
            await message.reply_text(
                "Выбери режим генерации WAN 2.5:",
                reply_markup=get_wan_menu(),
            )
            return True

        if normalized == "hailuo 2.3" or normalized == "hailuo":
            await message.reply_text(
                "Выбери режим генерации Hailuo 2.3:",
                reply_markup=get_hailuo_menu(),
            )
            return True

        if normalized == "seedance v1" or normalized == "seedance":
            await message.reply_text(
                "Выбери режим генерации Seedance V1:",
                reply_markup=get_seedance_menu(),
            )
            return True

        # Обработка "Grok Imagine" - может быть из меню Изображения или Видео
        if normalized == "grok imagine":
            # Определяем, из какого меню пришла команда:
            # Проверяем last_menu или активный video_mode
            last_menu = context.chat_data.get("last_menu")
            current_video_mode = context.chat_data.get("video_mode")
            
            # Если последнее меню было "video" или есть активный video_mode, показываем меню видео
            if last_menu == "video" or current_video_mode is not None:
                await message.reply_text(
                    "<b>🎥 Grok Imagine Video</b>\n\n"
                    "Выбери режим генерации:\n\n"
                    "• <b>Grok Imagine (text-to-video)</b> - создание видео из текстового описания\n"
                    "• <b>Grok Imagine (image-to-video)</b> - создание видео из изображения\n\n"
                    "Опиши видео для генерации. Можно указать: `aspect_ratio` (2:3, 3:2, 1:1), `mode` (fun, normal, spicy).",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_grok_video_menu(),
                )
            else:
                # Показываем меню изображений с подсказками
                await message.reply_text(
                    "<b>🎨 Grok Imagine</b>\n\n"
                    "Выбери режим генерации:\n\n"
                    "• <b>Grok Imagine (text-to-image)</b> - создание изображения из текстового описания\n"
                    "• <b>Grok Upscale</b> - увеличение разрешения изображения (нужен Task ID от Grok Imagine)\n\n"
                    "Опиши изображение для генерации. Поддерживаются соотношения сторон: 2:3, 3:2 или 1:1.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_grok_imagine_menu(),
                )
            return True

        if normalized == "seedream":
            await message.reply_text(
                "Выбери режим генерации Seedream V4:",
                reply_markup=get_seedream_menu(),
            )
            return True

        if normalized == "nana banana (text-to-image)":
            context.chat_data["image_mode"] = "nano_text"
            context.chat_data["image_model"] = "nano-banana"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Отлично! Опиши словами, какое изображение я должен сгенерировать. "
                "Выбери стиль (реализм, аниме, акварель, фантастика, ретро, неоновый свет), "
                "соотношение сторон (21:9, 16:9, 3:2, 4:3, 5:4, 1:1, 4:5, 3:4, 2:3, 9:16) "
                "и формат (jpeg, png).",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "nana banana (image-to-image)":
            context.chat_data["image_mode"] = "nano_image"
            context.chat_data["image_model"] = "nano-banana"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Отлично! Добавь одно или два изображения и опиши, какое изображение ты хочешь получить на их основе. "
                "Укажи стиль (реализм, аниме, акварель, фантастика, ретро, неоновый свет), "
                "соотношение сторон (21:9, 16:9, 3:2, 4:3, 5:4, 1:1, 4:5, 3:4, 2:3, 9:16) "
                "и формат (jpeg или png).",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "вернуться назад":
            # Если мы в меню Nana Banana Simple, возвращаемся к главному меню Nana Banana
            if context.chat_data.get("image_mode") in ["nano_text", "nano_image"]:
                context.chat_data.pop("image_mode", None)
                context.chat_data.pop("image_model", None)
                await message.reply_text(
                    "🎨 <b>Изображения</b>\n\n"
                    "Выбери модель для генерации изображений:",
                    reply_markup=get_image_menu(),
                    parse_mode=ParseMode.HTML,
            )
            return True

        if normalized == "gpt image 1 (edit)":
            context.chat_data["image_mode"] = "gpt_image1"
            context.chat_data["image_model"] = "gpt-image-1"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Отлично! Добавь одно или два изображения и подробно опиши, что нужно изменить. "
                "Эта модель работает только в режиме image-to-image, поэтому обязательно прикрепи референсы.",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "gpt image 1 (text-to-image)":
            context.chat_data["image_mode"] = "gpt_text"
            context.chat_data["image_model"] = "gpt-image-1-text"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Опиши, какое изображение нужно сгенерировать. При желании укажи соотношение сторон (21:9 ... 9:16) и формат (png, jpeg, webp).",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "grok imagine (text-to-image)":
            if not self._grok_kie:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data["image_mode"] = "grok_text"
            context.chat_data["image_model"] = "grok-imagine"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Опиши изображение для генерации в Grok Imagine. Поддерживаются соотношения 2:3, 3:2 или 1:1.",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "grok upscale":
            if not self._grok_kie:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_grok_imagine_menu(),
                )
                return True
            context.chat_data["image_mode"] = "grok_upscale"
            context.chat_data["image_model"] = "grok-imagine"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Отправь Task ID изображения, сгенерированного через Grok Imagine на Kie.ai, для увеличения разрешения.",
                reply_markup=get_grok_imagine_menu(),
            )
            return True

        if normalized == "grok imagine (text-to-video)":
            if not self._grok_kie:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_grok_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "grok_text_video"
            context.chat_data["video_model"] = "grok-imagine/text-to-video"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Опиши видео для генерации в Grok Imagine. "
                "Можно указать: `aspect_ratio` (2:3, 3:2, 1:1), `mode` (fun, normal, spicy).",
                reply_markup=get_grok_video_menu(),
            )
            return True

        if normalized == "grok imagine (image-to-video)":
            if not self._grok_kie:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_grok_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "grok_image_video"
            context.chat_data["video_model"] = "grok-imagine/image-to-video"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Добавь изображение и опиши видео для генерации в Grok Imagine. "
                "Можно указать: `task_id` (Task ID изображения Grok), `index` (0-5), `mode` (fun, normal, spicy).",
                reply_markup=get_grok_video_menu(),
            )
            return True

        if normalized == "qwen image (text-to-image)":
            if not self._qwen_image:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data["image_mode"] = "qwen_text"
            context.chat_data["image_model"] = "qwen-image"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Опиши изображение для генерации в Qwen Image. Поддерживаются соотношения: 1:1, 4:3, 3:4, 16:9, 9:16.",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "qwen image (image-to-image)":
            if not self._qwen_image:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data["image_mode"] = "qwen_image"
            context.chat_data["image_model"] = "qwen-image"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Добавь одно или два изображения и опиши, какое изображение нужно получить на их основе. "
                "Поддерживаются соотношения: 1:1, 4:3, 3:4, 16:9, 9:16.",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "flux 1.1 pro (text-to-image)":
            if not self._flux:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_text"
            context.chat_data["image_model"] = "flux-1.1-pro"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "Опиши изображение для генерации в Flux 1.1 Pro. Поддерживаются соотношения: 1:1, 4:3, 3:4, 16:9, 9:16, 21:9, 3:2, 2:3.",
                reply_markup=get_image_menu(),
            )
            return True

        if normalized == "flux kontext pro (edit image)":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_kontext"
            context.chat_data["image_model"] = "flux-kontext-pro"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎨 Flux Kontext Pro (Edit Image)</b>\n\n"
                "<b>Что это:</b>\n"
                "Мощная модель для редактирования изображений на основе текста. "
                "Позволяет точно изменять объекты, стили, цвета и другие элементы изображения "
                "с сохранением общего контекста и согласованности.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Добавь изображение, которое нужно отредактировать\n"
                "2. Опиши детально, что нужно изменить\n"
                "3. Укажи конкретные изменения: объекты, цвета, стиль, композицию\n\n"
                "<b>Что получишь:</b>\n"
                "• Отредактированное изображение высокого качества\n"
                "• Сохранение общего контекста и согласованности\n"
                "• Точное следование текстовому описанию\n"
                "• Время обработки: 30-60 секунд\n"
                "• Ссылку на отредактированное изображение\n\n"
                "<b>Примеры редактирования:</b>\n"
                "• \"Измени цвет неба на розовый\"\n"
                "• \"Добавь снег на землю\"\n"
                "• \"Замени машину на велосипед\"\n"
                "• \"Сделай стиль более реалистичным\"\n"
                "• \"Измени время суток на вечер\"",
                parse_mode=ParseMode.HTML,
                reply_markup=get_image_menu(),
            )
            return True

        # FLUX Kontext apps
        if normalized == "flux change haircut":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_change_haircut"
            context.chat_data["image_model"] = "flux-kontext-apps/change-haircut"
            # Инициализируем параметры (если их еще нет)
            if "flux_haircut_params" not in context.chat_data:
                context.chat_data["flux_haircut_params"] = {}
            context.chat_data.pop("media_group_data", None)

            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("ПРИЧЕСКИ", callback_data="flux_haircut_root"),
                        InlineKeyboardButton("ЦВЕТ ВОЛОС", callback_data="flux_haircolor_root"),
                    ],
                    [
                        InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset"),
                    ],
                ]
            )

            await message.reply_text(
                "💇 <b>FLUX Change Haircut</b>\n\n"
                "Прикрепите фото человека и выберите параметры прически ниже:",
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard,
            )
            return True

        if normalized == "flux portrait series":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_portrait_series"
            context.chat_data["image_model"] = "flux-kontext-apps/portrait-series"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>📸 FLUX Portrait Series</b>\n\n"
                "Прикрепи фото человека. Опционально укажи:\n"
                "• background: цвет или фон (например, black, white)\n"
                "• num_images: сколько портретов сгенерировать (1–20)\n"
                "• aspect_ratio, output_format, safety_tolerance\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_flux_menu(),
            )
            return True

        if normalized == "flux iconic locations":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_iconic_locations"
            context.chat_data["image_model"] = "flux-kontext-apps/iconic-locations"
            # Инициализируем параметры (если их еще нет)
            if "flux_iconic_locations_params" not in context.chat_data:
                context.chat_data["flux_iconic_locations_params"] = {}
            context.chat_data.pop("media_group_data", None)
            
            # Создаем кнопки выбора локации
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Эйфелева башня (Париж)", callback_data="flux_iconic_location_select:Eiffel Tower"),
                    ],
                    [
                        InlineKeyboardButton("Бурдж-Халифа (Дубай)", callback_data="flux_iconic_location_select:Burj Khalifa"),
                    ],
                    [
                        InlineKeyboardButton("Таймс-сквер (Нью-Йорк)", callback_data="flux_iconic_location_select:Times Square"),
                    ],
                    [
                        InlineKeyboardButton("Красная площадь (Москва)", callback_data="flux_iconic_location_select:Red Square"),
                    ],
                    [
                        InlineKeyboardButton("Москва Сити (Москва)", callback_data="flux_iconic_location_select:Moscow City"),
                    ],
                    [
                        InlineKeyboardButton("Перекрёсток Сибуя (Токио)", callback_data="flux_iconic_location_select:Shibuya Crossing"),
                    ],
                    [
                        InlineKeyboardButton("Храм Лемпуянг (Бали)", callback_data="flux_iconic_location_select:Lempuyang Temple"),
                    ],
                    [
                        InlineKeyboardButton("Колизей (Рим)", callback_data="flux_iconic_location_select:Colosseum"),
                    ],
                    [
                        InlineKeyboardButton("Биг-Бен (Лондон)", callback_data="flux_iconic_location_select:Big Ben"),
                    ],
                    [
                        InlineKeyboardButton("Оперный театр (Сидней)", callback_data="flux_iconic_location_select:Sydney Opera House"),
                    ],
                    [
                        InlineKeyboardButton("Свой вариант", callback_data="flux_iconic_location_custom"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться в меню", callback_data="flux_iconic_location_back_to_menu"),
                    ],
                ]
            )
            
            await message.reply_text(
                "🗺️ <b>FLUX Iconic Locations</b>\n\n"
                "Прикрепите свое фото и выберите локацию, где хотите сфотографироваться.",
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard,
            )
            return True

        if normalized == "flux impossible scenarios":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_impossible_scenarios"
            context.chat_data["image_model"] = "flux-kontext-apps/impossible-scenarios"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🚀 FLUX Impossible Scenarios</b>\n\n"
                "Прикрепи фото, и модель поместит тебя в экстремальные/фантастические сцены.\n"
                "Можно просто отправить фото без текста или добавить описание сцены.\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_flux_menu(),
            )
            return True

        if normalized == "flux cartoonify":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_cartoonify"
            context.chat_data["image_model"] = "flux-kontext-apps/cartoonify"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🧸 FLUX Cartoonify</b>\n\n"
                "Прикрепи изображение, чтобы превратить его в мультяшный стиль.\n"
                "Опционально: aspect_ratio, output_format.\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_flux_menu(),
            )
            return True

        if normalized == "flux text removal":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_text_removal"
            context.chat_data["image_model"] = "flux-kontext-apps/text-removal"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>✂️ FLUX Text Removal</b>\n\n"
                "Прикрепи изображение с надписями — модель удалит текст и восстановит фон.\n"
                "Опционально: aspect_ratio, output_format.\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_flux_menu(),
            )
            return True

        if normalized == "flux restore image":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_restore_image"
            context.chat_data["image_model"] = "flux-kontext-apps/restore-image"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🪄 FLUX Restore Image</b>\n\n"
                "Прикрепи старое или повреждённое фото — модель восстановит его, уберёт артефакты и улучшит качество.\n"
                "Опционально: output_format.\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_flux_menu(),
            )
            return True

        if normalized == "flux multi image":
            if not self._flux_kontext:
                await message.reply_text(
                    "❌ Replicate API недоступен. Проверьте REPLICATE_API_KEY в настройках.",
                    reply_markup=get_flux_menu(),
                )
                return True
            context.chat_data["image_mode"] = "flux_multi_image"
            context.chat_data["image_model"] = "flux-kontext-apps/multi-image-kontext-max"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🧩 FLUX Multi Image</b>\n\n"
                "Этот режим комбинирует <b>два изображения</b> в одно на основе текстового описания.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Отправь альбом (media group) с двумя изображениями или сообщение с двумя URL картинок.\n"
                "2. В подписи/сообщении опиши, как их нужно совместить (prompt).\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• aspect_ratio: 1:1, 3:2, 2:3, 16:9, 9:16 и др.\n"
                "• output_format: png или jpg\n"
                "• seed: число (для воспроизводимости)\n"
                "• safety_tolerance: 0–2\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_flux_menu(),
            )
            return True

        # Обработка кнопок Seedream V4
        if normalized == "seedream v4 (text-to-image)":
            if not self._seedream:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data["image_mode"] = "seedream_text"
            context.chat_data["image_model"] = "bytedance/seedream-v4-text-to-image"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎨 Seedream V4 (Text-to-Image)</b>\n\n"
                "Опиши изображение, которое нужно сгенерировать.\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• image_size: square, square_hd, portrait_4_3, portrait_3_2, portrait_16_9, landscape_4_3, landscape_3_2, landscape_16_9, landscape_21_9\n"
                "• image_resolution: 1K, 2K, 4K\n"
                "• max_images: 1-6\n"
                "• seed: число\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_seedream_menu(),
            )
            return True

        if normalized == "seedream v4 (edit)":
            if not self._seedream:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data["image_mode"] = "seedream_edit"
            context.chat_data["image_model"] = "bytedance/seedream-v4-edit"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🛠 Seedream V4 (Edit)</b>\n\n"
                "Прикрепи одно или несколько изображений (до 10) и опиши, что нужно изменить.\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• image_size: варианты как выше\n"
                "• image_resolution: 1K, 2K, 4K\n"
                "• max_images: 1-6\n"
                "• seed: число\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_seedream_menu(),
            )
            return True

        # Обработка кнопок Ideogram V3
        if normalized == "ideogram v3":
            if not self._ideogram:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_image_menu(),
                )
                return True
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("ideogram_mode", None)
            context.chat_data.pop("ideogram_params", None)
            await message.reply_text(
                "🎨 <b>Ideogram V3</b>\n\n"
                "Выбери режим генерации:",
                parse_mode=ParseMode.HTML,
                reply_markup=get_ideogram_menu(),
            )
            return True

        # Обработка кнопок подменю Ideogram V3
        if normalized == "text-to-image":
            if not self._ideogram:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_ideogram_menu(),
                )
                return True
            context.chat_data["ideogram_mode"] = "ideogram_text_to_image"
            context.chat_data["ideogram_params"] = {"step": "prompt"}
            await message.reply_text("Напишите промпт, какое изображение хотите получить.")
            return True

        if normalized == "редактирование":
            if not self._ideogram:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_ideogram_menu(),
                )
                return True
            # Проверяем, есть ли последнее сгенерированное изображение
            last_image = context.chat_data.get("ideogram_last_generated_image")
            if last_image:
                # Используем последнее изображение
                context.chat_data["ideogram_mode"] = "ideogram_remix"
                context.chat_data["ideogram_params"] = {
                    "step": "prompt",
                    "image_url": last_image,
                }
                await message.reply_text("Напишите промпт, какое изображение хотите получить.")
            else:
                # Нужно загрузить изображение
                context.chat_data["ideogram_mode"] = "ideogram_remix"
                context.chat_data["ideogram_params"] = {"step": "waiting_image"}
                await message.reply_text("Загрузите ваше изображение и напишите промпт, как вы хотите его изменить.")
            return True

        if normalized == "создать ai-персонаж":
            if not self._ideogram:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_ideogram_menu(),
                )
                return True
            context.chat_data["ideogram_mode"] = "ideogram_character"
            context.chat_data["ideogram_params"] = {"step": "waiting_image_prompt"}
            await message.reply_text("Загрузите изображение человека, для которого хотите создать AI-персонаж. Опишите изображение, которое хотите получить со своим AI-персонажем.")
            return True

        if normalized == "изменить ai-персонаж":
            if not self._ideogram:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_ideogram_menu(),
                )
                return True
            # Проверяем, есть ли последний сгенерированный персонаж
            last_character = context.chat_data.get("ideogram_last_character_image")
            if last_character:
                # Используем последний персонаж
                context.chat_data["ideogram_mode"] = "ideogram_character_edit"
                context.chat_data["ideogram_params"] = {
                    "step": "prompt",
                    "character_image_url": last_character,
                    "reference_image_url": last_character,  # Используем тот же как референс
                }
                await message.reply_text("Напишите промпт, какое изображение с вашим AI-персонажем хотите получить.")
            else:
                # Нужно загрузить изображения
                context.chat_data["ideogram_mode"] = "ideogram_character_edit"
                context.chat_data["ideogram_params"] = {"step": "waiting_character_image"}
                await message.reply_text(
                    "• Загрузите вашего AI-персонажа\n"
                    "• Загрузите референсное изображение для изменения AI-персонажа\n"
                    "• Опишите итоговое изображение, которое хотите получить."
                )
            return True

        if normalized == "ремикс ai-персонажа":
            if not self._ideogram:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_ideogram_menu(),
                )
                return True
            # Проверяем, есть ли последний сгенерированный персонаж
            last_character = context.chat_data.get("ideogram_last_character_image")
            if last_character:
                # Используем последний персонаж
                context.chat_data["ideogram_mode"] = "ideogram_character_remix"
                context.chat_data["ideogram_params"] = {
                    "step": "prompt",
                    "character_image_url": last_character,
                    "reference_image_url": last_character,  # Используем тот же как референс
                }
                await message.reply_text("Напишите промпт, какое изображение с вашим AI-персонажем хотите получить.")
            else:
                # Нужно загрузить изображения
                context.chat_data["ideogram_mode"] = "ideogram_character_remix"
                context.chat_data["ideogram_params"] = {"step": "waiting_character_image"}
                await message.reply_text(
                    "• Загрузите вашего AI-персонажа\n"
                    "• Загрузите референсное изображение для изменения AI-персонажа\n"
                    "• Опишите итоговое изображение, которое хотите получить."
                )
            return True

        # Обработка кнопок Veo 3.1
        if normalized == "veo 3.1 fast (text-to-video)":
            if not self._veo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "veo_text"
            context.chat_data["video_model"] = "veo3_fast"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Veo 3.1 Fast (Text-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Генерация видео из текстового описания без использования изображений. "
                "Модель Fast обеспечивает быструю генерацию с хорошим качеством.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Опиши детально, какое видео нужно создать\n"
                "2. Укажи действия, сцены, стиль и настроение\n"
                "3. Промпт автоматически переведется на английский\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео длительностью до 8 секунд\n"
                "• Соотношение сторон: 16:9 (горизонтальное) или 9:16 (вертикальное)\n"
                "• Время генерации: 2-5 минут\n"
                "• Ссылку на готовое видео\n\n"
                "<b>Пример промпта:</b>\n"
                "<i>\"Красивый закат над океаном, волны плавно накатывают на берег, "
                "в небе летают чайки, кинематографическое качество\"</i>",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        # Обработка кнопок Kling 2.5
        if normalized == "kling 2.5 (text-to-video)":
            if not self._kling:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "kling_text"
            context.chat_data["video_model"] = "kling/v2-5-turbo-text-to-video-pro"
            await message.reply_text(
                "<b>🎬 Kling 2.5 (Text-to-Video)</b>\n\n"
                "Опиши видео, которое нужно сгенерировать.\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• duration: 5 или 10\n"
                "• aspect_ratio: 16:9, 9:16, 1:1\n"
                "• negative_prompt: что избегать\n"
                "• cfg_scale: 0.0–1.0\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_kling_menu(),
            )
            return True

        if normalized == "kling 2.5 (image-to-video)":
            if not self._kling:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "kling_image"
            context.chat_data["video_model"] = "kling/v2-5-turbo-image-to-video-pro"
            # Инициализируем параметры (если их еще нет)
            if "kling_image_params" not in context.chat_data:
                context.chat_data["kling_image_params"] = {}
            
            # Создаем кнопки выбора длительности видео
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Видео 5 сек", callback_data="kling_image_duration:5"),
                        InlineKeyboardButton("Видео 10 сек", callback_data="kling_image_duration:10"),
                    ],
                ]
            )
            
            await message.reply_text(
                "🖼️ <b>Kling 2.5 (Image-to-Video)</b>\n\n"
                "Прикрепите изображение и опиши, какое видео нужно получить.",
                parse_mode=ParseMode.HTML,
                reply_markup=keyboard,
            )
            return True

        # Обработка кнопок WAN 2.5
        if normalized == "wan 2.5 (text-to-video)":
            if not self._wan:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "wan_text"
            context.chat_data["video_model"] = "wan/2-5-text-to-video"
            await message.reply_text(
                "<b>🎬 WAN 2.5 (Text-to-Video)</b>\n\n"
                "Опиши видео, которое нужно сгенерировать.\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• duration: 5 или 10\n"
                "• aspect_ratio: 16:9, 9:16, 1:1\n"
                "• resolution: 720p, 1080p (по умолчанию 1080p)\n"
                "• negative_prompt, enable_prompt_expansion (true/false), seed\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_wan_menu(),
            )
            return True

        # Обработка кнопок Hailuo 2.3
        if normalized == "hailuo 2.3 (image-to-video standard)":
            if not self._hailuo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "hailuo_standard"
            context.chat_data["video_model"] = "hailuo/2-3-image-to-video-standard"
            await message.reply_text(
                "<b>🖼️ Hailuo 2.3 (Image-to-Video Standard)</b>\n\n"
                "Прикрепи изображение и опиши анимацию.\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• duration: 6 или 10 (10 недоступно для 1080P)\n"
                "• resolution: 768P или 1080P (по умолчанию 768P)\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_hailuo_menu(),
            )
            return True

        if normalized == "hailuo 2.3 (image-to-video pro)":
            if not self._hailuo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "hailuo_pro"
            context.chat_data["video_model"] = "hailuo/2-3-image-to-video-pro"
            await message.reply_text(
                "<b>🖼️ Hailuo 2.3 (Image-to-Video Pro)</b>\n\n"
                "Прикрепи изображение и опиши анимацию.\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• duration: 6 или 10 (10 недоступно для 1080P)\n"
                "• resolution: 768P или 1080P (по умолчанию 768P)\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_hailuo_menu(),
            )
            return True

        # Обработка кнопок Seedance V1
        if normalized == "seedance v1 lite (text-to-video)":
            if not self._seedance:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "seedance_text_lite"
            context.chat_data["video_model"] = "bytedance/v1-lite-text-to-video"
            await message.reply_text(
                "<b>🎬 Seedance V1 Lite (Text-to-Video)</b>\n\n"
                "Опиши видео. Дополнительно: aspect_ratio (16:9, 4:3, 1:1, 3:4, 9:16, 9:21), resolution (480p/720p/1080p), duration (5/10), camera_fixed (true/false), seed, enable_safety_checker (true/false).",
                parse_mode=ParseMode.HTML,
                reply_markup=get_seedance_menu(),
            )
            return True

        if normalized == "seedance v1 pro (text-to-video)":
            if not self._seedance:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "seedance_text_pro"
            context.chat_data["video_model"] = "bytedance/v1-pro-text-to-video"
            await message.reply_text(
                "<b>🎬 Seedance V1 Pro (Text-to-Video)</b>\n\n"
                "Опиши видео. Дополнительно: aspect_ratio (21:9, 16:9, 4:3, 1:1, 3:4, 9:16), resolution (480p/720p/1080p), duration (5/10), camera_fixed, seed (-1 для случайного), enable_safety_checker.",
                parse_mode=ParseMode.HTML,
                reply_markup=get_seedance_menu(),
            )
            return True

        if normalized == "seedance v1 lite (image-to-video)":
            if not self._seedance:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "seedance_image_lite"
            context.chat_data["video_model"] = "bytedance/v1-lite-image-to-video"
            await message.reply_text(
                "<b>🖼️ Seedance V1 Lite (Image-to-Video)</b>\n\n"
                "Прикрепи изображение и опиши анимацию. Дополнительно: resolution (480p/720p/1080p), duration (5/10), camera_fixed, seed (-1 для случайного), enable_safety_checker, end_image_url.",
                parse_mode=ParseMode.HTML,
                reply_markup=get_seedance_menu(),
            )
            return True

        if normalized == "seedance v1 pro (image-to-video)":
            if not self._seedance:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "seedance_image_pro"
            context.chat_data["video_model"] = "bytedance/v1-pro-image-to-video"
            await message.reply_text(
                "<b>🖼️ Seedance V1 Pro (Image-to-Video)</b>\n\n"
                "Прикрепи изображение и опиши анимацию. Дополнительно: resolution (480p/720p/1080p), duration (5/10), camera_fixed, seed (-1 для случайного), enable_safety_checker.",
                parse_mode=ParseMode.HTML,
                reply_markup=get_seedance_menu(),
            )
            return True

        if normalized == "seedance v1 pro fast (image-to-video)":
            if not self._seedance:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "seedance_image_pro_fast"
            context.chat_data["video_model"] = "bytedance/v1-pro-fast-image-to-video"
            await message.reply_text(
                "<b>⚡ Seedance V1 Pro Fast (Image-to-Video)</b>\n\n"
                "Прикрепи изображение и опиши анимацию. Дополнительно: resolution (720p/1080p), duration (5/10).",
                parse_mode=ParseMode.HTML,
                reply_markup=get_seedance_menu(),
            )
            return True
        if normalized == "wan 2.5 (image-to-video)":
            if not self._wan:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "wan_image"
            context.chat_data["video_model"] = "wan/2-5-image-to-video"
            await message.reply_text(
                "<b>🖼️ WAN 2.5 (Image-to-Video)</b>\n\n"
                "Прикрепи изображение и опиши, какое видео нужно получить.\n\n"
                "<b>Параметры (опционально, пиши в тексте):</b>\n"
                "• duration: 5 или 10\n"
                "• resolution: 720p, 1080p (по умолчанию 1080p)\n"
                "• negative_prompt, enable_prompt_expansion (true/false), seed\n",
                parse_mode=ParseMode.HTML,
                reply_markup=get_wan_menu(),
            )
            return True
        if normalized == "veo 3.1 quality (text-to-video)":
            if not self._veo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "veo_text"
            context.chat_data["video_model"] = "veo3"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Veo 3.1 Quality (Text-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Генерация видео максимального качества из текстового описания. "
                "Модель Quality обеспечивает лучшее качество, но генерация занимает больше времени.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Опиши детально, какое видео нужно создать\n"
                "2. Укажи действия, сцены, стиль и настроение\n"
                "3. Промпт автоматически переведется на английский\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео длительностью до 8 секунд\n"
                "• Соотношение сторон: 16:9 (горизонтальное) или 9:16 (вертикальное)\n"
                "• Время генерации: 3-6 минут (дольше, чем Fast)\n"
                "• Максимальное качество изображения\n"
                "• Ссылку на готовое видео\n\n"
                "<b>Пример промпта:</b>\n"
                "<i>\"Красивый закат над океаном, волны плавно накатывают на берег, "
                "в небе летают чайки, кинематографическое качество\"</i>",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "veo 3.1 fast (image-to-video)":
            if not self._veo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "veo_image"
            context.chat_data["video_model"] = "veo3_fast"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Veo 3.1 Fast (Image-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Анимация статического изображения — превращение одного изображения в видео. "
                "Модель оживляет изображение, создавая движение и динамику.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Добавь одно изображение (можно отправить несколько, будет использовано первое)\n"
                "2. Опиши, как должно двигаться изображение\n"
                "3. Укажи направление движения, эффекты, стиль анимации\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео длительностью до 8 секунд\n"
                "• Соотношение сторон: 16:9 (горизонтальное) или 9:16 (вертикальное)\n"
                "• Время генерации: 2-5 минут\n"
                "• Анимированное изображение с плавным движением\n"
                "• Ссылку на готовое видео\n\n"
                "<b>Пример промпта:</b>\n"
                "<i>\"Изображение плавно приближается, камера медленно движется вперед, "
                "фон слегка размывается, кинематографическое движение\"</i>",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "veo 3.1 quality (image-to-video)":
            if not self._veo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "veo_image"
            context.chat_data["video_model"] = "veo3"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Veo 3.1 Quality (Image-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Анимация статического изображения с максимальным качеством. "
                "Модель Quality обеспечивает лучшее качество анимации, но генерация занимает больше времени.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Добавь одно изображение (можно отправить несколько, будет использовано первое)\n"
                "2. Опиши, как должно двигаться изображение\n"
                "3. Укажи направление движения, эффекты, стиль анимации\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео длительностью до 8 секунд\n"
                "• Соотношение сторон: 16:9 (горизонтальное) или 9:16 (вертикальное)\n"
                "• Время генерации: 3-6 минут (дольше, чем Fast)\n"
                "• Максимальное качество анимации\n"
                "• Ссылку на готовое видео\n\n"
                "<b>Пример промпта:</b>\n"
                "<i>\"Изображение плавно приближается, камера медленно движется вперед, "
                "фон слегка размывается, кинематографическое движение\"</i>",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        # Veo 3.1 Fast (2 images transition) - FIRST_AND_LAST_FRAMES_2_VIDEO
        if normalized == "veo 3.1 fast (2 images transition)":
            if not self._veo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "veo_transition"
            context.chat_data["video_model"] = "veo3_fast"
            context.chat_data["video_generation_type"] = "FIRST_AND_LAST_FRAMES_2_VIDEO"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Veo 3.1 Fast (2 Images Transition)</b>\n\n"
                "<b>Что это:</b>\n"
                "Создание видео-перехода между двумя изображениями. "
                "Первое изображение становится начальным кадром, второе — конечным кадром. "
                "Видео создает плавный переход между ними.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Добавь <b>ровно 2 изображения</b> (можно отправить несколько, будут использованы первые два)\n"
                "2. Первое изображение = начальный кадр видео\n"
                "3. Второе изображение = конечный кадр видео\n"
                "4. Опиши, как должен происходить переход (опционально)\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео длительностью до 8 секунд\n"
                "• Соотношение сторон: 16:9 (горизонтальное) или 9:16 (вертикальное)\n"
                "• Время генерации: 2-5 минут\n"
                "• Плавный переход от первого изображения ко второму\n"
                "• Ссылку на готовое видео\n\n"
                "<b>Пример использования:</b>\n"
                "1. Отправь 2 изображения: утро → вечер\n"
                "2. Получишь видео с переходом от утренней сцены к вечерней",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        # Veo 3.1 Fast (reference video) - REFERENCE_2_VIDEO
        if normalized == "veo 3.1 fast (reference video)":
            if not self._veo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "veo_reference"
            context.chat_data["video_model"] = "veo3_fast"
            context.chat_data["video_generation_type"] = "REFERENCE_2_VIDEO"
            context.chat_data["video_aspect_ratio"] = "16:9"  # Только 16:9 для REFERENCE_2_VIDEO
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Veo 3.1 Fast (Reference Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Генерация видео на основе референсных изображений. "
                "Изображения используются как референсы для стиля, композиции и содержания видео. "
                "Модель создает видео в стиле предоставленных изображений.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Добавь <b>1-3 изображения</b> для референса\n"
                "2. Опиши, какое видео нужно создать\n"
                "3. Видео будет создано в стиле референсных изображений\n\n"
                "<b>Ограничения:</b>\n"
                "• Только модель <b>Fast</b> (veo3_fast)\n"
                "• Только соотношение <b>16:9</b> (горизонтальное)\n"
                "• От 1 до 3 изображений\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео длительностью до 8 секунд\n"
                "• Соотношение сторон: 16:9\n"
                "• Время генерации: 2-5 минут\n"
                "• Видео в стиле референсных изображений\n"
                "• Ссылку на готовое видео\n\n"
                "<b>Пример использования:</b>\n"
                "1. Отправь 2-3 изображения в стиле аниме\n"
                "2. Опиши сцену: \"девушка идет по улице\"\n"
                "3. Получишь видео в стиле аниме",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        # Расширить видео Veo 3.1
        if normalized == "расширить видео veo 3.1":
            if not self._veo:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "veo_extend"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Расширить видео Veo 3.1</b>\n\n"
                "<b>Что это:</b>\n"
                "Продолжение существующего видео, созданного через Veo 3.1. "
                "Модель анализирует оригинальное видео и создает его продолжение на основе вашего описания.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Скопируй <b>Task ID</b> оригинального видео (выдается после генерации)\n"
                "2. Отправь в формате: <code>task_id: описание продолжения</code>\n"
                "3. Опиши, как должно продолжаться видео\n\n"
                "<b>Формат сообщения:</b>\n"
                "<code>veo_task_abcdef123456: собака продолжает бежать по парку, прыгает через препятствия</code>\n\n"
                "<b>Ограничения:</b>\n"
                "• Работает только с видео, созданными через Veo 3.1\n"
                "• Не работает с видео после генерации 1080P версии\n"
                "• Видео должно быть не старше 14 дней\n"
                "• Task ID должен быть валидным\n\n"
                "<b>Что получишь:</b>\n"
                "• Новое видео — продолжение оригинального\n"
                "• Время генерации: 2-5 минут\n"
                "• Новый Task ID для расширенного видео\n"
                "• Ссылку на готовое расширенное видео\n\n"
                "<b>Пример:</b>\n"
                "Оригинал: собака бежит по парку\n"
                "Расширение: собака продолжает бежать, прыгает через препятствия, играет с другими собаками",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        # Обработка кнопок Sora 2
        if normalized == "sora 2 (text-to-video)":
            if not self._sora2:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "sora2_text"
            context.chat_data["video_model"] = "sora-2-text-to-video"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Sora 2 (Text-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Генерация видео из текстового описания через Sora 2 от OpenAI. "
                "Реалистичное движение, физическая согласованность, улучшенный контроль над стилем и сценой.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Опиши детально, какое видео нужно создать\n"
                "2. Укажи действия, сцены, стиль и настроение\n"
                "3. Промпт автоматически переведется на английский\n\n"
                "<b>Параметры:</b>\n"
                "• Соотношение сторон: portrait (вертикальное) или landscape (горизонтальное)\n"
                "• Длительность: 10 или 15 секунд\n"
                "• Водяной знак удаляется автоматически\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео высокого качества\n"
                "• Время генерации: 2-5 минут\n"
                "• Ссылку на готовое видео\n"
                "• Task ID для дальнейших операций\n\n"
                "<b>Пример промпта:</b>\n"
                "<i>\"A professor stands at the front of a lively classroom, enthusiastically giving a lecture. "
                "On the blackboard behind him are colorful chalk diagrams.\"</i>",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "sora 2 (image-to-video)":
            if not self._sora2:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "sora2_image"
            context.chat_data["video_model"] = "sora-2-image-to-video"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Sora 2 (Image-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Генерация видео из изображения через Sora 2. "
                "Изображение используется как первый кадр, модель создает анимацию на основе промпта.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Добавь изображение (файл или ссылку)\n"
                "2. Опиши, какое движение или действие должно происходить\n"
                "3. Промпт автоматически переведется на английский\n\n"
                "<b>Параметры:</b>\n"
                "• Соотношение сторон: portrait или landscape\n"
                "• Длительность: 10 или 15 секунд\n"
                "• Водяной знак удаляется автоматически\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео с анимацией на основе изображения\n"
                "• Время генерации: 2-5 минут\n"
                "• Ссылку на готовое видео\n"
                "• Task ID для дальнейших операций\n\n"
                "<b>Пример:</b>\n"
                "Изображение: глиняная фигурка дирижера\n"
                "Промпт: \"A claymation conductor passionately leads a claymation orchestra\"",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "sora 2 pro (text-to-video)":
            if not self._sora2:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "sora2_pro_text"
            context.chat_data["video_model"] = "sora-2-pro-text-to-video"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Sora 2 Pro (Text-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Продвинутая версия Sora 2 с улучшенным качеством и контролем. "
                "Поддерживает выбор разрешения: Standard (720p) или High (1080p).\n\n"
                "<b>Как использовать:</b>\n"
                "1. Опиши детально, какое видео нужно создать\n"
                "2. Укажи действия, сцены, стиль и настроение\n"
                "3. Промпт автоматически переведется на английский\n\n"
                "<b>Параметры:</b>\n"
                "• Соотношение сторон: portrait или landscape\n"
                "• Длительность: 10 или 15 секунд\n"
                "• Разрешение: High (1080p) по умолчанию\n"
                "• Водяной знак удаляется автоматически\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео максимального качества\n"
                "• Время генерации: 3-6 минут\n"
                "• Ссылку на готовое видео\n"
                "• Task ID для дальнейших операций\n\n"
                "<b>Пример промпта:</b>\n"
                "<i>\"a happy dog running in the garden\"</i>",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "sora 2 pro (image-to-video)":
            if not self._sora2:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "sora2_pro_image"
            context.chat_data["video_model"] = "sora-2-pro-image-to-video"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Sora 2 Pro (Image-to-Video)</b>\n\n"
                "<b>Что это:</b>\n"
                "Продвинутая версия Sora 2 для генерации видео из изображений. "
                "Поддерживает выбор разрешения: Standard (720p) или High (1080p).\n\n"
                "<b>Как использовать:</b>\n"
                "1. Добавь изображение (файл или ссылку)\n"
                "2. Опиши, какое движение или действие должно происходить\n"
                "3. Промпт автоматически переведется на английский\n\n"
                "<b>Параметры:</b>\n"
                "• Соотношение сторон: portrait или landscape\n"
                "• Длительность: 10 или 15 секунд\n"
                "• Разрешение: Standard (720p) по умолчанию\n"
                "• Водяной знак удаляется автоматически\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео максимального качества\n"
                "• Время генерации: 3-6 минут\n"
                "• Ссылку на готовое видео\n"
                "• Task ID для дальнейших операций",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "sora 2 remix":
            if not self._sora2:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "sora2_remix"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Sora 2 Remix</b>\n\n"
                "<b>Что это:</b>\n"
                "Ремикс существующего видео Sora 2. Создает новую версию видео на основе оригинального Task ID и нового промпта.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Скопируй <b>Task ID</b> оригинального видео Sora 2 (выдается после генерации)\n"
                "2. Отправь в формате: <code>task_id: описание ремикса</code>\n"
                "3. Опиши, как нужно изменить видео\n\n"
                "<b>Формат сообщения:</b>\n"
                "<code>281e5b0abcdef123456: измени стиль на аниме, добавь больше движения</code>\n\n"
                "<b>Ограничения:</b>\n"
                "• Работает только с видео Sora 2 (не старше 6 часов)\n"
                "• Task ID должен быть валидным\n"
                "• Можно выбрать модель: Sora 2 или Sora 2 Pro\n\n"
                "<b>Что получишь:</b>\n"
                "• Новое видео — ремикс оригинального\n"
                "• Время генерации: 2-5 минут\n"
                "• Новый Task ID для ремикса\n"
                "• Ссылку на готовое видео",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "sora 2 storyboard":
            if not self._sora2:
                await message.reply_text(
                    "❌ Kie.ai API недоступен. Проверьте KIE_API_KEY в настройках.",
                    reply_markup=get_video_menu(),
                )
                return True
            context.chat_data["video_mode"] = "sora2_storyboard"
            context.chat_data["video_model"] = "sora-2-pro-storyboard"
            context.chat_data.pop("media_group_data", None)
            await message.reply_text(
                "<b>🎬 Sora 2 Pro Storyboard</b>\n\n"
                "<b>Что это:</b>\n"
                "Генерация storyboard (раскадровки) через Sora 2 Pro. "
                "Создает видео на основе изображений или без них.\n\n"
                "<b>Как использовать:</b>\n"
                "1. Опционально: добавь изображение для использования как входной кадр\n"
                "2. Выбери длительность видео (10, 15 или 25 секунд)\n"
                "3. Выбери соотношение сторон\n\n"
                "<b>Параметры:</b>\n"
                "• Длительность: 10, 15 или 25 секунд\n"
                "• Соотношение сторон: portrait или landscape\n"
                "• Изображение: опционально\n\n"
                "<b>Что получишь:</b>\n"
                "• Видео storyboard\n"
                "• Время генерации: 2-5 минут\n"
                "• Ссылку на готовое видео\n"
                "• Task ID для дальнейших операций",
                parse_mode=ParseMode.HTML,
                reply_markup=get_video_menu(),
            )
            return True

        if normalized == "создать промпт для изображения или видео":
            context.chat_data["prompt_mode"] = "image_video_prompt"
            await message.reply_text(
                "Опиши, для какого изображения или видео нужен промпт, и укажи желаемый стиль/формат. "
                "Я подготовлю промпт и сохраню его в таблицу."
            )
            return True

        if normalized == "создать промпт для grok image":
            context.chat_data["prompt_mode"] = "grok_prompt"
            await message.reply_text(
                "Опиши идею для изображения. Я сгенерирую прямой промпт для Grok Image без цензуры.",
                reply_markup=get_prompts_menu(),
            )
            return True

        return False

    async def handle_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        query = update.callback_query
        if not query:
            logger.error("handle_callback вызван без callback_query!")
            return
        
        if not query.data:
            await query.answer("Ошибка: нет данных в callback")
            return

        data = query.data

        # FLUX Change Haircut – корневое меню причесок
        if data == "flux_haircut_root":
            try:
                await query.answer()  # Отвечаем на callback сразу
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [InlineKeyboardButton("🎲 СЛУЧАЙНЫЙ ВЫБОР", callback_data="flux_haircut_random")],
                    [InlineKeyboardButton("✂️ КОРОТКИЕ СТРИЖКИ", callback_data="flux_haircut_short")],
                    [InlineKeyboardButton("💇 УКЛАДКИ / СТРУКТУРЫ ВОЛОС", callback_data="flux_haircut_styles")],
                    [InlineKeyboardButton("🐎 ХВОСТЫ", callback_data="flux_haircut_ponytails")],
                    [InlineKeyboardButton("💁‍♀️ ПУЧКИ И ВЫСОКИЕ УКЛАДКИ", callback_data="flux_haircut_buns")],
                    [InlineKeyboardButton("🪮 КОСЫ", callback_data="flux_haircut_braids")],
                    [InlineKeyboardButton("🌿 АФРО / ТВИСТЫ / ПЛЕТЕНИЯ", callback_data="flux_haircut_afro")],
                    [InlineKeyboardButton("✨ ПОЛУРАСПУЩЕННЫЕ", callback_data="flux_haircut_half_up")],
                    [InlineKeyboardButton("🎭 ТВОРЧЕСКИЕ / СЦЕНИЧЕСКИЕ СТИЛИ", callback_data="flux_haircut_creative")],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back_to_main"),
                    ],
                ]
            )
            try:
                await query.edit_message_text(
                    "Выберите один тип прически из списка ниже:",
                    reply_markup=keyboard,
                )
                logger.info("Меню причесок успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню причесок: {}", e)
                # Если не удалось отредактировать, отправляем новое сообщение
                try:
                    await query.message.reply_text(
                        "Выберите один тип прически из списка ниже:",
                        reply_markup=keyboard,
                    )
                    logger.info("Меню причесок отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню причесок: {}", e2)
            return

        # FLUX Change Haircut – меню "КОРОТКИЕ СТРИЖКИ"
        if data == "flux_haircut_short":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Пикси", callback_data="flux_haircut_select:Pixie Cut"),
                        InlineKeyboardButton("Пикси боковой", callback_data="flux_haircut_select:Sideswept Pixie"),
                        InlineKeyboardButton("Каре", callback_data="flux_haircut_select:Bob"),
                    ],
                    [
                        InlineKeyboardButton("Каре под углом", callback_data="flux_haircut_select:Angled Bob"),
                        InlineKeyboardButton("Каре A-силуэта", callback_data="flux_haircut_select:A-Line Bob"),
                        InlineKeyboardButton("Асим. каре", callback_data="flux_haircut_select:Asymmetrical Bob"),
                    ],
                    [
                        InlineKeyboardButton("Градуир. каре", callback_data="flux_haircut_select:Graduated Bob"),
                        InlineKeyboardButton("Инверт. каре", callback_data="flux_haircut_select:Inverted Bob"),
                        InlineKeyboardButton("Удлин. каре", callback_data="flux_haircut_select:Lob"),
                    ],
                    [
                        InlineKeyboardButton("Паж", callback_data="flux_haircut_select:Pageboy"),
                        InlineKeyboardButton("Шег", callback_data="flux_haircut_select:Shag"),
                        InlineKeyboardButton("Слоист. шег", callback_data="flux_haircut_select:Layered Shag"),
                    ],
                    [
                        InlineKeyboardButton("Рваные слои", callback_data="flux_haircut_select:Choppy Layers"),
                        InlineKeyboardButton("Каскад", callback_data="flux_haircut_select:Layered"),
                        InlineKeyboardButton("Бритвой", callback_data="flux_haircut_select:Razor Cut"),
                    ],
                    [
                        InlineKeyboardButton("Андеркат", callback_data="flux_haircut_select:Undercut"),
                        InlineKeyboardButton("Ирокез", callback_data="flux_haircut_select:Mohawk"),
                        InlineKeyboardButton("Фальш-ирок.", callback_data="flux_haircut_select:Faux Hawk"),
                    ],
                    [
                        InlineKeyboardButton("Ирокез фейд", callback_data="flux_haircut_select:Mohawk Fade"),
                        InlineKeyboardButton("Ёжик", callback_data="flux_haircut_select:Crew Cut"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретную прическу из категории <b>КОРОТКИЕ СТРИЖКИ</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню коротких стрижек успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню коротких стрижек: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретную прическу из категории <b>КОРОТКИЕ СТРИЖКИ</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню коротких стрижек отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню коротких стрижек: {}", e2)
            return

        # FLUX Change Haircut – меню "УКЛАДКИ / СТРУКТУРЫ ВОЛОС"
        if data == "flux_haircut_styles":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Прямые", callback_data="flux_haircut_select:Straight"),
                        InlineKeyboardButton("Выпрямл.", callback_data="flux_haircut_select:Straightened"),
                        InlineKeyboardButton("Волнистые", callback_data="flux_haircut_select:Wavy"),
                    ],
                    [
                        InlineKeyboardButton("Мягк. волны", callback_data="flux_haircut_select:Soft Waves"),
                        InlineKeyboardButton("Гламур. волны", callback_data="flux_haircut_select:Glamorous Waves"),
                        InlineKeyboardButton("Голлив. волны", callback_data="flux_haircut_select:Hollywood Waves"),
                    ],
                    [
                        InlineKeyboardButton("Кудрявые", callback_data="flux_haircut_select:Curly"),
                        InlineKeyboardButton("Растреп.", callback_data="flux_haircut_select:Tousled"),
                        InlineKeyboardButton("Перья", callback_data="flux_haircut_select:Feathered"),
                    ],
                    [
                        InlineKeyboardButton("Пальч. волны", callback_data="flux_haircut_select:Finger Waves"),
                        InlineKeyboardButton("Хим. завивка", callback_data="flux_haircut_select:Perm"),
                        InlineKeyboardButton("Омбре", callback_data="flux_haircut_select:Ombré"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретную укладку из категории <b>УКЛАДКИ / СТРУКТУРЫ ВОЛОС</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню укладок успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню укладок: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретную укладку из категории <b>УКЛАДКИ / СТРУКТУРЫ ВОЛОС</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню укладок отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню укладок: {}", e2)
            return

        # FLUX Change Haircut – меню "ХВОСТЫ"
        if data == "flux_haircut_ponytails":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Высокий хвост", callback_data="flux_haircut_select:High Ponytail"),
                        InlineKeyboardButton("Низкий хвост", callback_data="flux_haircut_select:Low Ponytail"),
                    ],
                    [
                        InlineKeyboardButton("Хвост с косой", callback_data="flux_haircut_select:Braided Ponytail"),
                        InlineKeyboardButton("Пузырч. хвост", callback_data="flux_haircut_select:Bubble Ponytail"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретный хвост из категории <b>ХВОСТЫ</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню хвостов успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню хвостов: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретный хвост из категории <b>ХВОСТЫ</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню хвостов отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню хвостов: {}", e2)
            return

        # FLUX Change Haircut – меню "ПУЧКИ И ВЫСОКИЕ УКЛАДКИ"
        if data == "flux_haircut_buns":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Небреж. пучок", callback_data="flux_haircut_select:Messy Bun"),
                        InlineKeyboardButton("Верхний пучок", callback_data="flux_haircut_select:Top Knot"),
                        InlineKeyboardButton("Балет. пучок", callback_data="flux_haircut_select:Ballerina Bun"),
                    ],
                    [
                        InlineKeyboardButton("Укладка банан", callback_data="flux_haircut_select:Banana Clip Updo"),
                        InlineKeyboardButton("Закруч. пучок", callback_data="flux_haircut_select:Twisted Bun"),
                        InlineKeyboardButton("Шиньон", callback_data="flux_haircut_select:Chignon"),
                    ],
                    [
                        InlineKeyboardButton("Простой шиньон", callback_data="flux_haircut_select:Simple Chignon"),
                        InlineKeyboardButton("Небреж. шиньон", callback_data="flux_haircut_select:Messy Chignon"),
                        InlineKeyboardButton("Высокая прич.", callback_data="flux_haircut_select:Updo"),
                    ],
                    [
                        InlineKeyboardButton("Небреж. укладка", callback_data="flux_haircut_select:Messy Updo"),
                        InlineKeyboardButton("Узловая укладка", callback_data="flux_haircut_select:Knotted Updo"),
                        InlineKeyboardButton("Франц. твист", callback_data="flux_haircut_select:French Twist"),
                    ],
                    [
                        InlineKeyboardButton("Прич. франц. твист", callback_data="flux_haircut_select:French Twist Updo"),
                        InlineKeyboardButton("Франц. ролл", callback_data="flux_haircut_select:French Roll"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретную укладку из категории <b>ПУЧКИ И ВЫСОКИЕ УКЛАДКИ</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню пучков и высоких укладок успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню пучков: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретную укладку из категории <b>ПУЧКИ И ВЫСОКИЕ УКЛАДКИ</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню пучков отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню пучков: {}", e2)
            return

        # FLUX Change Haircut – меню "КОСЫ"
        if data == "flux_haircut_braids":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Франц. коса", callback_data="flux_haircut_select:French Braid"),
                        InlineKeyboardButton("Голланд. коса", callback_data="flux_haircut_select:Dutch Braid"),
                        InlineKeyboardButton("Рыбий хвост", callback_data="flux_haircut_select:Fishtail Braid"),
                    ],
                    [
                        InlineKeyboardButton("Франц. рыбий хвост", callback_data="flux_haircut_select:French Fishtail Braid"),
                        InlineKeyboardButton("Коса-водопад", callback_data="flux_haircut_select:Waterfall Braid"),
                        InlineKeyboardButton("Канат. коса", callback_data="flux_haircut_select:Rope Braid"),
                    ],
                    [
                        InlineKeyboardButton("Сердце", callback_data="flux_haircut_select:Heart Braid"),
                        InlineKeyboardButton("Пузырч. коса", callback_data="flux_haircut_select:Bubble Braid"),
                        InlineKeyboardButton("Ореол", callback_data="flux_haircut_select:Halo Braid"),
                    ],
                    [
                        InlineKeyboardButton("Коса-корона", callback_data="flux_haircut_select:Crown Braid"),
                        InlineKeyboardButton("Плет. корона", callback_data="flux_haircut_select:Braided Crown"),
                        InlineKeyboardButton("2 голланд. косы", callback_data="flux_haircut_select:Double Dutch Braids"),
                    ],
                    [
                        InlineKeyboardButton("Балет. косы", callback_data="flux_haircut_select:Ballerina Braids"),
                        InlineKeyboardButton("Доярки", callback_data="flux_haircut_select:Milkmaid Braids"),
                        InlineKeyboardButton("Богемные", callback_data="flux_haircut_select:Bohemian Braids"),
                    ],
                    [
                        InlineKeyboardButton("Небреж. рыбий хвост", callback_data="flux_haircut_select:Messy Fishtail Braid"),
                        InlineKeyboardButton("Бокс-брайдс", callback_data="flux_haircut_select:Box Braids"),
                        InlineKeyboardButton("Афрокосы", callback_data="flux_haircut_select:Cornrows"),
                    ],
                    [
                        InlineKeyboardButton("Косы крючком", callback_data="flux_haircut_select:Crochet Braids"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретную косу из категории <b>КОСЫ</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню кос успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню кос: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретную косу из категории <b>КОСЫ</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню кос отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню кос: {}", e2)
            return

        # FLUX Change Haircut – меню "АФРО / ТВИСТЫ / ПЛЕТЕНИЯ"
        if data == "flux_haircut_afro":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Узлы банту", callback_data="flux_haircut_select:Bantu Knots"),
                        InlineKeyboardButton("Дреды", callback_data="flux_haircut_select:Dreadlocks"),
                        InlineKeyboardButton("Афрокосы", callback_data="flux_haircut_select:Cornrows"),
                    ],
                    [
                        InlineKeyboardButton("Плоск. твист", callback_data="flux_haircut_select:Flat Twist"),
                        InlineKeyboardButton("Твист-корона", callback_data="flux_haircut_select:Crown Twist"),
                        InlineKeyboardButton("Твист-аут", callback_data="flux_haircut_select:Twist Out"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретную прическу из категории <b>АФРО / ТВИСТЫ / ПЛЕТЕНИЯ</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню афро/твистов/плетений успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню афро: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретную прическу из категории <b>АФРО / ТВИСТЫ / ПЛЕТЕНИЯ</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню афро отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню афро: {}", e2)
            return

        # FLUX Change Haircut – меню "ПОЛУРАСПУЩЕННЫЕ"
        if data == "flux_haircut_half_up":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Полурасп.", callback_data="flux_haircut_select:Half-Up, Half-Down"),
                        InlineKeyboardButton("Полурасп. с пучком", callback_data="flux_haircut_select:Half-Up Top Knot"),
                        InlineKeyboardButton("Полурасп. с твистом", callback_data="flux_haircut_select:Twisted Half-Updo"),
                    ],
                    [
                        InlineKeyboardButton("Бант из волос", callback_data="flux_haircut_select:Hair Bow"),
                        InlineKeyboardButton("Скрути, закрепи", callback_data="flux_haircut_select:Twist and Pin Updo"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретную прическу из категории <b>ПОЛУРАСПУЩЕННЫЕ</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню полураспущенных успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню полураспущенных: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретную прическу из категории <b>ПОЛУРАСПУЩЕННЫЕ</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню полураспущенных отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню полураспущенных: {}", e2)
            return

        # FLUX Change Haircut – меню "ТВОРЧЕСКИЕ / СЦЕНИЧЕСКИЕ СТИЛИ"
        if data == "flux_haircut_creative":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Космич. пучки", callback_data="flux_haircut_select:Space Buns"),
                        InlineKeyboardButton("Пучок с ободком", callback_data="flux_haircut_select:Messy Bun with Headband"),
                        InlineKeyboardButton("Пучок с платком", callback_data="flux_haircut_select:Messy Bun with Scarf"),
                    ],
                    [
                        InlineKeyboardButton("Зигзаг. пробор", callback_data="flux_haircut_select:Zig-Zag Part"),
                        InlineKeyboardButton("Ретро-роллы", callback_data="flux_haircut_select:Victory Rolls"),
                        InlineKeyboardButton("Улей", callback_data="flux_haircut_select:Beehive"),
                    ],
                    [
                        InlineKeyboardButton("Буффант", callback_data="flux_haircut_select:Bouffant"),
                        InlineKeyboardButton("Бант из волос", callback_data="flux_haircut_select:Hair Bow"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите конкретную прическу из категории <b>ТВОРЧЕСКИЕ / СЦЕНИЧЕСКИЕ СТИЛИ</b>:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню творческих стилей успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню творческих стилей: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите конкретную прическу из категории <b>ТВОРЧЕСКИЕ / СЦЕНИЧЕСКИЕ СТИЛИ</b>:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню творческих стилей отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню творческих стилей: {}", e2)
            return

        # FLUX Change Haircut – кнопка "Вернуться назад" из подменю
        if data == "flux_haircut_back":
            try:
                await query.answer("Возврат к меню категорий")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Возвращаемся к корневому меню причесок
            keyboard = InlineKeyboardMarkup(
                [
                    [InlineKeyboardButton("🎲 СЛУЧАЙНЫЙ ВЫБОР", callback_data="flux_haircut_random")],
                    [InlineKeyboardButton("✂️ КОРОТКИЕ СТРИЖКИ", callback_data="flux_haircut_short")],
                    [InlineKeyboardButton("💇 УКЛАДКИ / СТРУКТУРЫ ВОЛОС", callback_data="flux_haircut_styles")],
                    [InlineKeyboardButton("🐎 ХВОСТЫ", callback_data="flux_haircut_ponytails")],
                    [InlineKeyboardButton("💁‍♀️ ПУЧКИ И ВЫСОКИЕ УКЛАДКИ", callback_data="flux_haircut_buns")],
                    [InlineKeyboardButton("🪮 КОСЫ", callback_data="flux_haircut_braids")],
                    [InlineKeyboardButton("🌿 АФРО / ТВИСТЫ / ПЛЕТЕНИЯ", callback_data="flux_haircut_afro")],
                    [InlineKeyboardButton("✨ ПОЛУРАСПУЩЕННЫЕ", callback_data="flux_haircut_half_up")],
                    [InlineKeyboardButton("🎭 ТВОРЧЕСКИЕ / СЦЕНИЧЕСКИЕ СТИЛИ", callback_data="flux_haircut_creative")],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back_to_main"),
                    ],
                ]
            )
            try:
                await query.edit_message_text(
                    "Выберите один тип прически из списка ниже:",
                    reply_markup=keyboard,
                )
                logger.info("Возврат к корневому меню причесок выполнен")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите один тип прически из списка ниже:",
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Change Haircut – возврат к начальному меню
        if data == "flux_haircut_back_to_main":
            try:
                await query.answer("Возврат к начальному меню")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Возвращаемся к начальному меню FLUX Change Haircut
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("ПРИЧЕСКИ", callback_data="flux_haircut_root"),
                        InlineKeyboardButton("ЦВЕТ ВОЛОС", callback_data="flux_haircolor_root"),
                    ]
                ]
            )
            try:
                await query.edit_message_text(
                    "💇 <b>FLUX Change Haircut</b>\n\n"
                    "Прикрепите фото человека и выберите параметры прически ниже:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Возврат к начальному меню FLUX Change Haircut выполнен")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "💇 <b>FLUX Change Haircut</b>\n\n"
                        "Прикрепите фото человека и выберите параметры прически ниже:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Change Haircut – обработка выбора конкретной прически
        if data.startswith("flux_haircut_select:"):
            haircut_name_en = data.split(":", 1)[1]
            
            # Словарь перевода английских названий в русские
            haircut_translations = {
                "Pixie Cut": "Пикси",
                "Sideswept Pixie": "Пикси с боковым пробором",
                "Bob": "Каре",
                "Angled Bob": "Каре под углом",
                "A-Line Bob": "Каре A-силуэта",
                "Asymmetrical Bob": "Асимметричное каре",
                "Graduated Bob": "Градуированное каре",
                "Inverted Bob": "Инвертированное каре",
                "Lob": "Удлинённое каре",
                "Pageboy": "Паж",
                "Shag": "Шег",
                "Layered Shag": "Слоистый шег",
                "Choppy Layers": "Рваные слои",
                "Layered": "Каскад",
                "Razor Cut": "Стрижка бритвой",
                "Undercut": "Андеркат",
                "Mohawk": "Ирокез",
                "Faux Hawk": "Фальш-ирокез",
                "Mohawk Fade": "Ирокез с фейдом",
                "Crew Cut": "Ёжик",
                # Укладки / Структуры волос
                "Straight": "Прямые",
                "Straightened": "Выпрямленные",
                "Wavy": "Волнистые",
                "Soft Waves": "Мягкие волны",
                "Glamorous Waves": "Гламурные волны",
                "Hollywood Waves": "Голливудские волны",
                "Curly": "Кудрявые",
                "Tousled": "Растреплённые",
                "Feathered": "Перья",
                "Finger Waves": "Пальчиковые волны",
                "Perm": "Химическая завивка",
                "Ombré": "Омбре",
                # Хвосты
                "High Ponytail": "Высокий хвост",
                "Low Ponytail": "Низкий хвост",
                "Braided Ponytail": "Хвост с косой",
                "Bubble Ponytail": "Пузырчатый хвост",
                # Пучки и высокие укладки
                "Messy Bun": "Небрежный пучок",
                "Top Knot": "Верхний пучок",
                "Ballerina Bun": "Балетный пучок",
                "Banana Clip Updo": "Укладка с бананом",
                "Twisted Bun": "Закрученный пучок",
                "Chignon": "Шиньон",
                "Simple Chignon": "Простой шиньон",
                "Messy Chignon": "Небрежный шиньон",
                "Updo": "Высокая причёска",
                "Messy Updo": "Небрежная высокая укладка",
                "Knotted Updo": "Узловая укладка",
                "French Twist": "Французский твист",
                "French Twist Updo": "Прическа с французским твистом",
                "French Roll": "Французский ролл",
                # Косы
                "French Braid": "Французская коса",
                "Dutch Braid": "Голландская коса",
                "Fishtail Braid": "Рыбий хвост",
                "French Fishtail Braid": "Французский рыбий хвост",
                "Waterfall Braid": "Коса-водопад",
                "Rope Braid": "Канатная коса",
                "Heart Braid": "Сердце",
                "Bubble Braid": "Пузырчатая коса",
                "Halo Braid": "Ореол",
                "Crown Braid": "Коса-корона",
                "Braided Crown": "Плетёная корона",
                "Double Dutch Braids": "Две голландские косы",
                "Ballerina Braids": "Балетные косы",
                "Milkmaid Braids": "Доярки",
                "Bohemian Braids": "Богемные",
                "Messy Fishtail Braid": "Небрежный рыбий хвост",
                "Box Braids": "Бокс-брайдс",
                "Cornrows": "Афрокосы",
                "Crochet Braids": "Косы крючком",
                # Афро / Твисты / Плетения
                "Bantu Knots": "Узлы банту",
                "Dreadlocks": "Дреды",
                "Flat Twist": "Плоский твист",
                "Crown Twist": "Твист-корона",
                "Twist Out": "Твист-аут",
                # Полураспущенные
                "Half-Up, Half-Down": "Полураспущенные",
                "Half-Up Top Knot": "Полураспущенные с верхним пучком",
                "Twisted Half-Updo": "Полураспущенные с твистом",
                "Hair Bow": "Бант из волос",
                "Twist and Pin Updo": "Прическа \"скрути и закрепи\"",
                # Творческие / Сценические стили
                "Space Buns": "Космические пучки",
                "Messy Bun with Headband": "Пучок с ободком",
                "Messy Bun with Scarf": "Пучок с платком",
                "Zig-Zag Part": "Зигзагообразный пробор",
                "Victory Rolls": "Ретро-роллы",
                "Beehive": "Улей",
                "Bouffant": "Буффант (начёс)",
            }
            
            haircut_name_ru = haircut_translations.get(haircut_name_en, haircut_name_en)
            
            try:
                await query.answer(f"Выбрана прическа: {haircut_name_ru}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Сохраняем выбранную прическу в chat_data (английское название для API)
            if "flux_haircut_params" not in context.chat_data:
                context.chat_data["flux_haircut_params"] = {}
            context.chat_data["flux_haircut_params"]["haircut"] = haircut_name_en
            
            # Проверяем, все ли параметры выбраны (фото, прическа, цвет)
            params = context.chat_data.get("flux_haircut_params", {})
            photo = params.get("photo")
            haircut = params.get("haircut")
            hair_color = params.get("hair_color")
            
            if photo and haircut and hair_color:
                # Все параметры выбраны, можно отправлять запрос
                keyboard = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("🚀 Отправить", callback_data="flux_haircut_generate"),
                        ],
                        [
                            InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset"),
                        ],
                    ]
                )
                await query.edit_message_text(
                    f"✅ Прическа выбрана: <b>{haircut_name_ru}</b>\n\n"
                    f"📸 Фото: ✓\n"
                    f"💇 Прическа: ✓\n"
                    f"🎨 Цвет: ✓\n\n"
                    f"Все параметры выбраны! Нажмите \"🚀 Отправить\" для обработки.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            else:
                missing = []
                if not photo:
                    missing.append("📸 фото")
                if not haircut:
                    missing.append("💇 прическу")
                if not hair_color:
                    missing.append("🎨 цвет волос")
                
                # Создаем кнопки для быстрого доступа к выбору недостающих параметров
                buttons = []
                if not haircut:
                    buttons.append([InlineKeyboardButton("💇 ПРИЧЕСКИ", callback_data="flux_haircut_root")])
                if not hair_color:
                    buttons.append([InlineKeyboardButton("🎨 ЦВЕТ ВОЛОС", callback_data="flux_haircolor_root")])
                # Всегда добавляем кнопку "Сбросить"
                buttons.append([InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset")])
                
                keyboard = InlineKeyboardMarkup(buttons) if buttons else None
                
                await query.edit_message_text(
                    f"✅ Прическа выбрана: <b>{haircut_name_ru}</b>\n\n"
                    f"Осталось выбрать: {', '.join(missing)}",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            return

        # FLUX Change Haircut – корневое меню цветов волос
        if data == "flux_haircolor_root":
            try:
                await query.answer()
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Блонд", callback_data="flux_haircolor_select:Blonde"),
                        InlineKeyboardButton("Брюнет", callback_data="flux_haircolor_select:Brunette"),
                        InlineKeyboardButton("Чёрный", callback_data="flux_haircolor_select:Black"),
                    ],
                    [
                        InlineKeyboardButton("Тёмно-каштан.", callback_data="flux_haircolor_select:Dark Brown"),
                        InlineKeyboardButton("Средне-каштан.", callback_data="flux_haircolor_select:Medium Brown"),
                        InlineKeyboardButton("Светло-каштан.", callback_data="flux_haircolor_select:Light Brown"),
                    ],
                    [
                        InlineKeyboardButton("Рыже-каштан.", callback_data="flux_haircolor_select:Auburn"),
                        InlineKeyboardButton("Медный", callback_data="flux_haircolor_select:Copper"),
                        InlineKeyboardButton("Рыжий", callback_data="flux_haircolor_select:Red"),
                    ],
                    [
                        InlineKeyboardButton("Клубн. блонд", callback_data="flux_haircolor_select:Strawberry Blonde"),
                        InlineKeyboardButton("Платин. блонд", callback_data="flux_haircolor_select:Platinum Blonde"),
                        InlineKeyboardButton("Серебристый", callback_data="flux_haircolor_select:Silver"),
                    ],
                    [
                        InlineKeyboardButton("Белый", callback_data="flux_haircolor_select:White"),
                        InlineKeyboardButton("Синий", callback_data="flux_haircolor_select:Blue"),
                        InlineKeyboardButton("Фиолетовый", callback_data="flux_haircolor_select:Purple"),
                    ],
                    [
                        InlineKeyboardButton("Розовый", callback_data="flux_haircolor_select:Pink"),
                        InlineKeyboardButton("Зелёный", callback_data="flux_haircolor_select:Green"),
                        InlineKeyboardButton("Сине-чёрный", callback_data="flux_haircolor_select:Blue-Black"),
                    ],
                    [
                        InlineKeyboardButton("Золот. блонд", callback_data="flux_haircolor_select:Golden Blonde"),
                        InlineKeyboardButton("Медовый блонд", callback_data="flux_haircolor_select:Honey Blonde"),
                        InlineKeyboardButton("Карамельный", callback_data="flux_haircolor_select:Caramel"),
                    ],
                    [
                        InlineKeyboardButton("Каштановый", callback_data="flux_haircolor_select:Chestnut"),
                        InlineKeyboardButton("Махагон", callback_data="flux_haircolor_select:Mahogany"),
                        InlineKeyboardButton("Бордовый", callback_data="flux_haircolor_select:Burgundy"),
                    ],
                    [
                        InlineKeyboardButton("Глубок. чёрный", callback_data="flux_haircolor_select:Jet Black"),
                        InlineKeyboardButton("Пепельно-каштан.", callback_data="flux_haircolor_select:Ash Brown"),
                        InlineKeyboardButton("Пепельный блонд", callback_data="flux_haircolor_select:Ash Blonde"),
                    ],
                    [
                        InlineKeyboardButton("Титановый", callback_data="flux_haircolor_select:Titanium"),
                        InlineKeyboardButton("Розовое золото", callback_data="flux_haircolor_select:Rose Gold"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться назад", callback_data="flux_haircut_back_to_main"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "Выберите цвет волос:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Меню цветов волос успешно отредактировано")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения с меню цветов: {}", e)
                try:
                    await query.message.reply_text(
                        "Выберите цвет волос:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                    logger.info("Меню цветов отправлено как новое сообщение")
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения с меню цветов: {}", e2)
            return

        # FLUX Change Haircut – обработка выбора цвета волос
        if data.startswith("flux_haircolor_select:"):
            hair_color_en = data.split(":", 1)[1]
            
            # Словарь перевода английских названий цветов в русские
            hair_color_translations = {
                "Blonde": "Блонд",
                "Brunette": "Брюнет / Шатен",
                "Black": "Чёрный",
                "Dark Brown": "Тёмно-каштановый",
                "Medium Brown": "Средне-каштановый",
                "Light Brown": "Светло-каштановый",
                "Auburn": "Рыже-каштановый",
                "Copper": "Медный",
                "Red": "Рыжий",
                "Strawberry Blonde": "Клубничный блонд",
                "Platinum Blonde": "Платиновый блонд",
                "Silver": "Серебристый",
                "White": "Белый",
                "Blue": "Синий",
                "Purple": "Фиолетовый",
                "Pink": "Розовый",
                "Green": "Зелёный",
                "Blue-Black": "Сине-чёрный",
                "Golden Blonde": "Золотистый блонд",
                "Honey Blonde": "Медовый блонд",
                "Caramel": "Карамельный",
                "Chestnut": "Каштановый",
                "Mahogany": "Красное дерево (махагон)",
                "Burgundy": "Бордовый",
                "Jet Black": "Глубокий чёрный",
                "Ash Brown": "Пепельно-каштановый",
                "Ash Blonde": "Пепельный блонд",
                "Titanium": "Титановый",
                "Rose Gold": "Розовое золото",
            }
            
            hair_color_ru = hair_color_translations.get(hair_color_en, hair_color_en)
            
            try:
                await query.answer(f"Выбран цвет: {hair_color_ru}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Сохраняем выбранный цвет в chat_data (английское название для API)
            if "flux_haircut_params" not in context.chat_data:
                context.chat_data["flux_haircut_params"] = {}
            context.chat_data["flux_haircut_params"]["hair_color"] = hair_color_en
            
            # Проверяем, все ли параметры выбраны (фото, прическа, цвет)
            params = context.chat_data.get("flux_haircut_params", {})
            photo = params.get("photo")
            haircut = params.get("haircut")
            hair_color = params.get("hair_color")
            
            if photo and haircut and hair_color:
                # Все параметры выбраны, можно отправлять запрос
                keyboard = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("🚀 Отправить", callback_data="flux_haircut_generate"),
                        ],
                        [
                            InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset"),
                        ],
                    ]
                )
                await query.edit_message_text(
                    f"✅ Цвет выбран: <b>{hair_color_ru}</b>\n\n"
                    f"📸 Фото: ✓\n"
                    f"💇 Прическа: ✓\n"
                    f"🎨 Цвет: ✓\n\n"
                    f"Все параметры выбраны! Нажмите \"🚀 Отправить\" для обработки.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            else:
                missing = []
                if not photo:
                    missing.append("📸 фото")
                if not haircut:
                    missing.append("💇 прическу")
                if not hair_color:
                    missing.append("🎨 цвет волос")
                
                # Создаем кнопки для быстрого доступа к выбору недостающих параметров
                buttons = []
                if not haircut:
                    buttons.append([InlineKeyboardButton("💇 ПРИЧЕСКИ", callback_data="flux_haircut_root")])
                if not hair_color:
                    buttons.append([InlineKeyboardButton("🎨 ЦВЕТ ВОЛОС", callback_data="flux_haircolor_root")])
                # Всегда добавляем кнопку "Сбросить"
                buttons.append([InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset")])
                
                keyboard = InlineKeyboardMarkup(buttons) if buttons else None
                
                await query.edit_message_text(
                    f"✅ Цвет выбран: <b>{hair_color_ru}</b>\n\n"
                    f"Осталось выбрать: {', '.join(missing)}",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            return

        # FLUX Change Haircut – запуск генерации с выбранными параметрами
        if data == "flux_haircut_generate":
            try:
                await query.answer("Запускаю генерацию...")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Получаем параметры из chat_data
            params = context.chat_data.get("flux_haircut_params", {})
            photo_url = params.get("photo")
            haircut = params.get("haircut")
            hair_color = params.get("hair_color")
            
            if not photo_url or not haircut or not hair_color:
                try:
                    await query.message.reply_text(
                        "❌ Не все параметры выбраны. Пожалуйста, выберите фото, прическу и цвет волос.",
                    )
                except Exception as e:
                    logger.exception("Ошибка при отправке сообщения об ошибке: {}", e)
                return
            
            # Формируем prompt на основе выбранных параметров
            prompt = f"Give them a {haircut} haircut with {hair_color} colored hair."
            
            # Запускаем генерацию
            try:
                await self._handle_flux_app_single_image(
                    chat_id=query.message.chat_id,
                    message=query.message,
                    prompt=prompt,
                    image_url=photo_url,
                    model_name="flux-kontext-apps/change-haircut",
                    app_title="FLUX Change Haircut",
                    context=context,
                )
            except Exception as e:
                logger.exception("Ошибка при генерации: {}", e)
                try:
                    await query.message.reply_text(
                        f"❌ Ошибка при генерации: {e}",
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке сообщения об ошибке: {}", e2)
            return

        # FLUX Change Haircut – продолжить с тем же фото
        if data == "flux_haircut_continue_same_photo":
            try:
                await query.answer("Продолжаем с тем же фото")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Сохраняем URL фото, но очищаем прическу и цвет
            photo_url = None
            if "flux_haircut_params" in context.chat_data:
                photo_url = context.chat_data["flux_haircut_params"].get("photo")
                # Очищаем только прическу и цвет, фото оставляем
                context.chat_data["flux_haircut_params"] = {"photo": photo_url}
            
            # Показываем начальное меню для выбора прически и цвета
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("ПРИЧЕСКИ", callback_data="flux_haircut_root"),
                        InlineKeyboardButton("ЦВЕТ ВОЛОС", callback_data="flux_haircolor_root"),
                    ],
                    [
                        InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "💇 <b>FLUX Change Haircut</b>\n\n"
                    "📸 Фото уже выбрано. Выберите параметры прически ниже:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Продолжение с тем же фото, возврат к выбору параметров")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "💇 <b>FLUX Change Haircut</b>\n\n"
                        "📸 Фото уже выбрано. Выберите параметры прически ниже:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Change Haircut – сброс всех параметров
        if data == "flux_haircut_reset":
            try:
                await query.answer("Все параметры сброшены")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Очищаем все сохраненные параметры
            if "flux_haircut_params" in context.chat_data:
                context.chat_data["flux_haircut_params"] = {}
            context.chat_data.pop("flux_haircut_params", None)
            
            # Возвращаемся к начальному меню FLUX Change Haircut
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("ПРИЧЕСКИ", callback_data="flux_haircut_root"),
                        InlineKeyboardButton("ЦВЕТ ВОЛОС", callback_data="flux_haircolor_root"),
                    ],
                    [
                        InlineKeyboardButton("🔄 Сбросить", callback_data="flux_haircut_reset"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "💇 <b>FLUX Change Haircut</b>\n\n"
                    "Прикрепите фото человека и выберите параметры прически ниже:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
                logger.info("Параметры FLUX Change Haircut сброшены, возврат к начальному меню")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "💇 <b>FLUX Change Haircut</b>\n\n"
                        "Прикрепите фото человека и выберите параметры прически ниже:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Iconic Locations – обработка выбора локации
        if data.startswith("flux_iconic_location_select:"):
            location_en = data.split(":", 1)[1]
            
            # Словарь перевода английских названий локаций в русские
            location_translations = {
                "Eiffel Tower": "Эйфелева башня (Париж)",
                "Burj Khalifa": "Бурдж-Халифа (Дубай)",
                "Times Square": "Таймс-сквер (Нью-Йорк)",
                "Red Square": "Красная площадь (Москва)",
                "Moscow City": "Москва Сити (Москва)",
                "Shibuya Crossing": "Перекрёсток Сибуя (Токио)",
                "Lempuyang Temple": "Храм Лемпуянг (Бали)",
                "Colosseum": "Колизей (Рим)",
                "Big Ben": "Биг-Бен (Лондон)",
                "Sydney Opera House": "Оперный театр (Сидней)",
            }
            
            location_ru = location_translations.get(location_en, location_en)
            
            try:
                await query.answer(f"Выбрана локация: {location_ru}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Сохраняем выбранную локацию в chat_data (английское название для API)
            if "flux_iconic_locations_params" not in context.chat_data:
                context.chat_data["flux_iconic_locations_params"] = {}
            context.chat_data["flux_iconic_locations_params"]["location"] = location_en
            
            # Проверяем, есть ли фото
            params = context.chat_data.get("flux_iconic_locations_params", {})
            photo = params.get("photo")
            
            if photo:
                # Фото есть, можно отправлять запрос
                keyboard = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("🚀 Отправить", callback_data="flux_iconic_location_generate"),
                        ],
                        [
                            InlineKeyboardButton("🔄 Изменить локацию", callback_data="flux_iconic_location_change_location"),
                        ],
                    ]
                )
                await query.edit_message_text(
                    f"✅ Локация выбрана: <b>{location_ru}</b>\n\n"
                    f"📸 Фото: ✓\n"
                    f"📍 Локация: ✓\n\n"
                    f"Все параметры выбраны! Нажмите \"🚀 Отправить\" для обработки.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            else:
                # Фото нет, показываем сообщение с просьбой отправить фото
                keyboard = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("🔄 Изменить локацию", callback_data="flux_iconic_location_change_location"),
                        ],
                    ]
                )
                await query.edit_message_text(
                    f"✅ Локация выбрана: <b>{location_ru}</b>\n\n"
                    f"Осталось отправить фото.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            return

        # FLUX Iconic Locations – выбор "Свой вариант"
        if data == "flux_iconic_location_custom":
            try:
                await query.answer("Введите свой вариант локации")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Устанавливаем флаг, что пользователь выбрал свой вариант
            if "flux_iconic_locations_params" not in context.chat_data:
                context.chat_data["flux_iconic_locations_params"] = {}
            context.chat_data["flux_iconic_locations_params"]["custom_location"] = True
            
            try:
                await query.edit_message_text(
                    "✍️ <b>Свой вариант локации</b>\n\n"
                    "Напишите свой вариант локации для фото.",
                    parse_mode=ParseMode.HTML,
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "✍️ <b>Свой вариант локации</b>\n\n"
                        "Напишите свой вариант локации для фото.",
                        parse_mode=ParseMode.HTML,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Iconic Locations – запуск генерации с выбранными параметрами
        if data == "flux_iconic_location_generate":
            try:
                await query.answer("Запускаю генерацию...")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Получаем параметры из chat_data
            params = context.chat_data.get("flux_iconic_locations_params", {})
            photo_url = params.get("photo")
            location = params.get("location")
            
            if not photo_url or not location:
                try:
                    await query.message.reply_text(
                        "❌ Не все параметры выбраны. Пожалуйста, выберите фото и локацию.",
                    )
                except Exception as e:
                    logger.exception("Ошибка при отправке сообщения об ошибке: {}", e)
                return
            
            # Формируем prompt на основе выбранной локации
            prompt = location
            
            # Запускаем генерацию
            try:
                await self._handle_flux_app_single_image(
                    chat_id=query.message.chat_id,
                    message=query.message,
                    prompt=prompt,
                    image_url=photo_url,
                    model_name="flux-kontext-apps/iconic-locations",
                    app_title="FLUX Iconic Locations",
                    context=context,
                )
            except Exception as e:
                logger.exception("Ошибка при генерации: {}", e)
                try:
                    await query.message.reply_text(
                        f"❌ Ошибка при генерации: {e}",
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке сообщения об ошибке: {}", e2)
            return

        # FLUX Iconic Locations – продолжить фотосессию
        if data == "flux_iconic_location_continue":
            try:
                await query.answer("Продолжаем фотосессию")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Сохраняем URL фото, но очищаем локацию
            photo_url = None
            if "flux_iconic_locations_params" in context.chat_data:
                photo_url = context.chat_data["flux_iconic_locations_params"].get("photo")
                # Очищаем только локацию, фото оставляем
                context.chat_data["flux_iconic_locations_params"] = {"photo": photo_url}
            
            # Показываем кнопки для выбора действия
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("📸 Изменить фото", callback_data="flux_iconic_location_reset"),
                        InlineKeyboardButton("📍 Выбрать локацию", callback_data="flux_iconic_location_change_location"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "📸 <b>Продолжить фотосессию</b>\n\n"
                    "Выберите действие:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "📸 <b>Продолжить фотосессию</b>\n\n"
                        "Выберите действие:",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Iconic Locations – изменить локацию
        if data == "flux_iconic_location_change_location":
            try:
                await query.answer("Выбор локации")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Показываем меню выбора локации
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Эйфелева башня (Париж)", callback_data="flux_iconic_location_select:Eiffel Tower"),
                    ],
                    [
                        InlineKeyboardButton("Бурдж-Халифа (Дубай)", callback_data="flux_iconic_location_select:Burj Khalifa"),
                    ],
                    [
                        InlineKeyboardButton("Таймс-сквер (Нью-Йорк)", callback_data="flux_iconic_location_select:Times Square"),
                    ],
                    [
                        InlineKeyboardButton("Красная площадь (Москва)", callback_data="flux_iconic_location_select:Red Square"),
                    ],
                    [
                        InlineKeyboardButton("Москва Сити (Москва)", callback_data="flux_iconic_location_select:Moscow City"),
                    ],
                    [
                        InlineKeyboardButton("Перекрёсток Сибуя (Токио)", callback_data="flux_iconic_location_select:Shibuya Crossing"),
                    ],
                    [
                        InlineKeyboardButton("Храм Лемпуянг (Бали)", callback_data="flux_iconic_location_select:Lempuyang Temple"),
                    ],
                    [
                        InlineKeyboardButton("Колизей (Рим)", callback_data="flux_iconic_location_select:Colosseum"),
                    ],
                    [
                        InlineKeyboardButton("Биг-Бен (Лондон)", callback_data="flux_iconic_location_select:Big Ben"),
                    ],
                    [
                        InlineKeyboardButton("Оперный театр (Сидней)", callback_data="flux_iconic_location_select:Sydney Opera House"),
                    ],
                    [
                        InlineKeyboardButton("Свой вариант", callback_data="flux_iconic_location_custom"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться в меню", callback_data="flux_iconic_location_back_to_menu"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "📍 <b>Выберите локацию</b>\n\n"
                    "Где хотите сфотографироваться?",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "📍 <b>Выберите локацию</b>\n\n"
                        "Где хотите сфотографироваться?",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Iconic Locations – сброс всех параметров
        if data == "flux_iconic_location_reset":
            try:
                await query.answer("Все параметры сброшены")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Очищаем все сохраненные параметры
            if "flux_iconic_locations_params" in context.chat_data:
                context.chat_data["flux_iconic_locations_params"] = {}
            context.chat_data.pop("flux_iconic_locations_params", None)
            
            # Возвращаемся к начальному меню FLUX Iconic Locations
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Эйфелева башня (Париж)", callback_data="flux_iconic_location_select:Eiffel Tower"),
                    ],
                    [
                        InlineKeyboardButton("Бурдж-Халифа (Дубай)", callback_data="flux_iconic_location_select:Burj Khalifa"),
                    ],
                    [
                        InlineKeyboardButton("Таймс-сквер (Нью-Йорк)", callback_data="flux_iconic_location_select:Times Square"),
                    ],
                    [
                        InlineKeyboardButton("Красная площадь (Москва)", callback_data="flux_iconic_location_select:Red Square"),
                    ],
                    [
                        InlineKeyboardButton("Москва Сити (Москва)", callback_data="flux_iconic_location_select:Moscow City"),
                    ],
                    [
                        InlineKeyboardButton("Перекрёсток Сибуя (Токио)", callback_data="flux_iconic_location_select:Shibuya Crossing"),
                    ],
                    [
                        InlineKeyboardButton("Храм Лемпуянг (Бали)", callback_data="flux_iconic_location_select:Lempuyang Temple"),
                    ],
                    [
                        InlineKeyboardButton("Колизей (Рим)", callback_data="flux_iconic_location_select:Colosseum"),
                    ],
                    [
                        InlineKeyboardButton("Биг-Бен (Лондон)", callback_data="flux_iconic_location_select:Big Ben"),
                    ],
                    [
                        InlineKeyboardButton("Оперный театр (Сидней)", callback_data="flux_iconic_location_select:Sydney Opera House"),
                    ],
                    [
                        InlineKeyboardButton("Свой вариант", callback_data="flux_iconic_location_custom"),
                    ],
                    [
                        InlineKeyboardButton("⬅️ Вернуться в меню", callback_data="flux_iconic_location_back_to_menu"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    "🗺️ <b>FLUX Iconic Locations</b>\n\n"
                    "Прикрепите свое фото и выберите локацию, где хотите сфотографироваться.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "🗺️ <b>FLUX Iconic Locations</b>\n\n"
                        "Прикрепите свое фото и выберите локацию, где хотите сфотографироваться.",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # FLUX Iconic Locations – вернуться в меню
        if data == "flux_iconic_location_back_to_menu":
            try:
                await query.answer("Возврат в меню")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Очищаем режим
            context.chat_data.pop("image_mode", None)
            context.chat_data.pop("image_model", None)
            context.chat_data.pop("flux_iconic_locations_params", None)
            
            # Показываем главное меню (нужно импортировать get_flux_menu или get_image_menu)
            from ..telegram_handlers.keyboards import get_flux_menu
            
            try:
                await query.edit_message_text(
                    "⬅️ <b>Возврат в меню</b>",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_flux_menu(),
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        "⬅️ <b>Возврат в меню</b>",
                        parse_mode=ParseMode.HTML,
                        reply_markup=get_flux_menu(),
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # Kling Image-to-Video – обработка выбора длительности видео
        if data.startswith("kling_image_duration:"):
            duration = data.split(":", 1)[1]
            
            try:
                await query.answer(f"Выбрана длительность: {duration} сек")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            # Сохраняем выбранную длительность в chat_data
            if "kling_image_params" not in context.chat_data:
                context.chat_data["kling_image_params"] = {}
            context.chat_data["kling_image_params"]["duration"] = duration
            
            # Обновляем сообщение с подтверждением выбора
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton("Видео 5 сек", callback_data="kling_image_duration:5"),
                        InlineKeyboardButton("Видео 10 сек", callback_data="kling_image_duration:10"),
                    ],
                ]
            )
            
            try:
                await query.edit_message_text(
                    f"✅ Длительность выбрана: <b>{duration} сек</b>\n\n"
                    "🖼️ <b>Kling 2.5 (Image-to-Video)</b>\n\n"
                    "Прикрепите изображение и опиши, какое видео нужно получить.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=keyboard,
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
                try:
                    await query.message.reply_text(
                        f"✅ Длительность выбрана: <b>{duration} сек</b>\n\n"
                        "🖼️ <b>Kling 2.5 (Image-to-Video)</b>\n\n"
                        "Прикрепите изображение и опиши, какое видео нужно получить.",
                        parse_mode=ParseMode.HTML,
                        reply_markup=keyboard,
                    )
                except Exception as e2:
                    logger.exception("Ошибка при отправке нового сообщения: {}", e2)
            return

        # Обработка callback'ов Ideogram
        if data.startswith("ideogram_style:"):
            style = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["style"] = style
            params["step"] = "image_size"
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбран стиль: {style}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Square", callback_data="ideogram_size:square")],
                [InlineKeyboardButton("Square HD", callback_data="ideogram_size:square_hd")],
                [InlineKeyboardButton("Portrait 3:4", callback_data="ideogram_size:portrait_4_3")],
                [InlineKeyboardButton("Portrait 9:16", callback_data="ideogram_size:portrait_16_9")],
                [InlineKeyboardButton("Landscape 4:3", callback_data="ideogram_size:landscape_4_3")],
                [InlineKeyboardButton("Landscape 16:9", callback_data="ideogram_size:landscape_16_9")],
            ])
            
            try:
                await query.edit_message_text("Выберите формат изображения", reply_markup=keyboard)
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data.startswith("ideogram_size:"):
            image_size = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["image_size"] = image_size
            params["step"] = "num_images"
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбран формат: {image_size}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("1", callback_data="ideogram_num:1"),
                 InlineKeyboardButton("2", callback_data="ideogram_num:2")],
                [InlineKeyboardButton("3", callback_data="ideogram_num:3"),
                 InlineKeyboardButton("4", callback_data="ideogram_num:4")],
            ])
            
            try:
                await query.edit_message_text("Выберите количество изображений", reply_markup=keyboard)
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data.startswith("ideogram_num:"):
            num_images = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["num_images"] = num_images
            params["step"] = "negative_prompt_choice"
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбрано изображений: {num_images}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Хочу указать", callback_data="ideogram_negative:yes")],
                [InlineKeyboardButton("Не буду указывать", callback_data="ideogram_negative:no")],
            ])
            
            try:
                await query.edit_message_text(
                    "Если хотите, можете указать, чего не должно быть на изображении",
                    reply_markup=keyboard
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data.startswith("ideogram_negative:"):
            choice = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            
            if choice == "yes":
                params["step"] = "negative_prompt"
                context.chat_data["ideogram_params"] = params
                try:
                    await query.answer("Ожидаю описание")
                except Exception as e:
                    logger.exception("Ошибка при ответе на callback: {}", e)
                try:
                    await query.edit_message_text("Напишите, чего не должно быть на изображении.")
                except Exception as e:
                    logger.exception("Ошибка при редактировании сообщения: {}", e)
            else:
                # Пропускаем negative prompt, переходим к генерации
                context.chat_data["ideogram_params"] = params
                message = query.message
                chat = message.chat
                await self._start_ideogram_text_to_image_generation(chat.id, message, params, context)
            return

        if data == "ideogram_repeat:yes":
            # Повторяем генерацию с новым промптом
            context.chat_data["ideogram_params"] = {"step": "prompt"}
            try:
                await query.answer("Ожидаю новый промпт")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text("Напишите промпт, какое изображение хотите получить.")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_repeat:no":
            # Возвращаемся в меню Ideogram V3
            context.chat_data.pop("ideogram_mode", None)
            context.chat_data.pop("ideogram_params", None)
            try:
                await query.answer("Возврат в меню")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text(
                    "🎨 <b>Ideogram V3</b>\n\n"
                    "Выбери режим генерации:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_ideogram_menu(),
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_edit_last":
            # Переходим к редактированию последнего изображения
            last_image = context.chat_data.get("ideogram_last_generated_image")
            if not last_image:
                try:
                    await query.answer("Нет сохраненного изображения", show_alert=True)
                except Exception as e:
                    logger.exception("Ошибка при ответе на callback: {}", e)
                return
            
            context.chat_data["ideogram_mode"] = "ideogram_remix"
            context.chat_data["ideogram_params"] = {
                "step": "prompt",
                "image_url": last_image,
            }
            try:
                await query.answer("Ожидаю промпт для редактирования")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text("Напишите промпт, какое изображение хотите получить.")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        # Callback'и для remix
        if data.startswith("ideogram_remix_num:"):
            num_images = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["num_images"] = num_images
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбрано изображений: {num_images}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            message = query.message
            chat = message.chat
            await self._start_ideogram_remix_generation(chat.id, message, params, context)
            return

        if data == "ideogram_remix_new":
            context.chat_data["ideogram_mode"] = "ideogram_remix"
            context.chat_data["ideogram_params"] = {"step": "waiting_image"}
            try:
                await query.answer("Ожидаю новое изображение")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text("Загрузите ваше изображение и напишите промпт, как вы хотите его изменить.")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_remix_edit_this":
            last_image = context.chat_data.get("ideogram_last_generated_image")
            if last_image:
                context.chat_data["ideogram_mode"] = "ideogram_remix"
                context.chat_data["ideogram_params"] = {
                    "step": "prompt",
                    "image_url": last_image,
                }
                try:
                    await query.answer("Ожидаю промпт")
                except Exception as e:
                    logger.exception("Ошибка при ответе на callback: {}", e)
                try:
                    await query.edit_message_text("Напишите промпт, какое изображение хотите получить.")
                except Exception as e:
                    logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_remix_edit_other":
            context.chat_data["ideogram_mode"] = "ideogram_remix"
            context.chat_data["ideogram_params"] = {"step": "waiting_image"}
            try:
                await query.answer("Ожидаю новое изображение")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text("Загрузите ваше изображение и напишите промпт, как вы хотите его изменить.")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_remix_back":
            context.chat_data.pop("ideogram_mode", None)
            context.chat_data.pop("ideogram_params", None)
            try:
                await query.answer("Возврат в меню")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text(
                    "🎨 <b>Ideogram V3</b>\n\n"
                    "Выбери режим генерации:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_ideogram_menu(),
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        # Callback'и для character
        if data.startswith("ideogram_char_style:"):
            style = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["style"] = style
            params["step"] = "image_size"
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбран стиль: {style}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Square", callback_data="ideogram_char_size:square")],
                [InlineKeyboardButton("Square HD", callback_data="ideogram_char_size:square_hd")],
                [InlineKeyboardButton("Portrait 3:4", callback_data="ideogram_char_size:portrait_4_3")],
                [InlineKeyboardButton("Portrait 9:16", callback_data="ideogram_char_size:portrait_16_9")],
                [InlineKeyboardButton("Landscape 4:3", callback_data="ideogram_char_size:landscape_4_3")],
                [InlineKeyboardButton("Landscape 16:9", callback_data="ideogram_char_size:landscape_16_9")],
            ])
            
            try:
                await query.edit_message_text("Выберите формат изображения", reply_markup=keyboard)
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data.startswith("ideogram_char_size:"):
            image_size = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["image_size"] = image_size
            params["step"] = "num_images"
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбран формат: {image_size}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("1", callback_data="ideogram_char_num:1"),
                 InlineKeyboardButton("2", callback_data="ideogram_char_num:2")],
                [InlineKeyboardButton("3", callback_data="ideogram_char_num:3"),
                 InlineKeyboardButton("4", callback_data="ideogram_char_num:4")],
            ])
            
            try:
                await query.edit_message_text("Выберите количество изображений", reply_markup=keyboard)
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data.startswith("ideogram_char_num:"):
            num_images = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["num_images"] = num_images
            params["step"] = "negative_prompt_choice"
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбрано изображений: {num_images}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("Хочу указать", callback_data="ideogram_char_negative:yes")],
                [InlineKeyboardButton("Не буду указывать", callback_data="ideogram_char_negative:no")],
            ])
            
            try:
                await query.edit_message_text(
                    "Если хотите, можете указать, чего не должно быть на изображении",
                    reply_markup=keyboard
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data.startswith("ideogram_char_negative:"):
            choice = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            
            if choice == "yes":
                params["step"] = "negative_prompt"
                context.chat_data["ideogram_params"] = params
                try:
                    await query.answer("Ожидаю описание")
                except Exception as e:
                    logger.exception("Ошибка при ответе на callback: {}", e)
                try:
                    await query.edit_message_text("Напишите, чего не должно быть на изображении.")
                except Exception as e:
                    logger.exception("Ошибка при редактировании сообщения: {}", e)
            else:
                context.chat_data["ideogram_params"] = params
                message = query.message
                chat = message.chat
                await self._start_ideogram_character_generation(chat.id, message, params, context)
            return

        if data == "ideogram_char_new":
            context.chat_data["ideogram_mode"] = "ideogram_character"
            context.chat_data["ideogram_params"] = {"step": "waiting_image_prompt"}
            try:
                await query.answer("Ожидаю изображение и промпт")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text("Загрузите изображение человека, для которого хотите создать AI-персонаж. Опишите изображение, которое хотите получить со своим AI-персонажем.")
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_char_edit":
            last_character = context.chat_data.get("ideogram_last_character_image")
            if last_character:
                context.chat_data["ideogram_mode"] = "ideogram_character_remix"
                context.chat_data["ideogram_params"] = {
                    "step": "prompt",
                    "character_image_url": last_character,
                    "reference_image_url": last_character,
                }
                try:
                    await query.answer("Ожидаю промпт")
                except Exception as e:
                    logger.exception("Ошибка при ответе на callback: {}", e)
                try:
                    await query.edit_message_text("Напишите промпт, какое изображение с вашим AI-персонажем хотите получить.")
                except Exception as e:
                    logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        # Callback'и для character-edit
        if data.startswith("ideogram_char_edit_num:"):
            num_images = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["num_images"] = num_images
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбрано изображений: {num_images}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            message = query.message
            chat = message.chat
            await self._start_ideogram_character_edit_generation(chat.id, message, params, context)
            return

        if data == "ideogram_char_edit_continue":
            # Повторяем редактирование
            last_character = context.chat_data.get("ideogram_last_character_image")
            if last_character:
                context.chat_data["ideogram_mode"] = "ideogram_character_edit"
                context.chat_data["ideogram_params"] = {
                    "step": "prompt",
                    "character_image_url": last_character,
                    "reference_image_url": last_character,
                }
                try:
                    await query.answer("Ожидаю промпт")
                except Exception as e:
                    logger.exception("Ошибка при ответе на callback: {}", e)
                try:
                    await query.edit_message_text("Напишите промпт, какое изображение с вашим AI-персонажем хотите получить.")
                except Exception as e:
                    logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_char_edit_back":
            context.chat_data.pop("ideogram_mode", None)
            context.chat_data.pop("ideogram_params", None)
            try:
                await query.answer("Возврат в меню")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text(
                    "🎨 <b>Ideogram V3</b>\n\n"
                    "Выбери режим генерации:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_ideogram_menu(),
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        # Callback'и для character-remix
        if data.startswith("ideogram_char_remix_num:"):
            num_images = data.split(":", 1)[1]
            params = context.chat_data.get("ideogram_params", {})
            params["num_images"] = num_images
            context.chat_data["ideogram_params"] = params
            
            try:
                await query.answer(f"Выбрано изображений: {num_images}")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            
            message = query.message
            chat = message.chat
            await self._start_ideogram_character_remix_generation(chat.id, message, params, context)
            return

        if data == "ideogram_char_remix_continue":
            # Повторяем ремикс
            last_character = context.chat_data.get("ideogram_last_character_image")
            if last_character:
                context.chat_data["ideogram_mode"] = "ideogram_character_remix"
                context.chat_data["ideogram_params"] = {
                    "step": "prompt",
                    "character_image_url": last_character,
                    "reference_image_url": last_character,
                }
                try:
                    await query.answer("Ожидаю промпт")
                except Exception as e:
                    logger.exception("Ошибка при ответе на callback: {}", e)
                try:
                    await query.edit_message_text("Напишите промпт, какое изображение с вашим AI-персонажем хотите получить.")
                except Exception as e:
                    logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        if data == "ideogram_char_remix_back":
            context.chat_data.pop("ideogram_mode", None)
            context.chat_data.pop("ideogram_params", None)
            try:
                await query.answer("Возврат в меню")
            except Exception as e:
                logger.exception("Ошибка при ответе на callback: {}", e)
            try:
                await query.edit_message_text(
                    "🎨 <b>Ideogram V3</b>\n\n"
                    "Выбери режим генерации:",
                    parse_mode=ParseMode.HTML,
                    reply_markup=get_ideogram_menu(),
                )
            except Exception as e:
                logger.exception("Ошибка при редактировании сообщения: {}", e)
            return

        # Обрабатываем callback'и для проверки статуса
        if data.startswith("grok_status:"):
            prediction_id = data.split(":", 1)[1]
            logger.info(f"Проверка статуса Grok Image для prediction_id: {prediction_id}")
            
            try:
                # Отвечаем на callback сразу, чтобы пользователь видел реакцию
                await query.answer("Проверяю статус…")
            except Exception as exc:
                logger.exception("Ошибка при ответе на callback: {}", exc)
            
            try:
                # Используем только Kie.ai
                if not self._grok_kie:
                    raise RuntimeError("Kie.ai API недоступен для проверки статуса")
                
                status, record = await self._grok_kie.fetch_status(prediction_id)
                logger.info(f"Статус от Kie.ai для {prediction_id}: {status}")
            except Exception as exc:  # noqa: BLE001
                logger.exception("Ошибка при получении статуса: {}", exc)
                try:
                    await query.edit_message_text(
                        f"❌ Не удалось получить статус: {str(exc)}\n\n"
                        f"Prediction ID: {prediction_id}"
                    )
                except Exception as edit_exc:
                    logger.exception("Ошибка при редактировании сообщения: {}", edit_exc)
                    try:
                        await query.message.reply_text(
                            f"❌ Не удалось получить статус: {str(exc)}"
                        )
                    except Exception as reply_exc:
                        logger.exception("Ошибка при отправке ответа: {}", reply_exc)
                return

            if status == "success":
                try:
                    url = None
                    
                    # Формат Kie.ai: resultJson содержит JSON с resultUrls
                    result_json = record.get("resultJson") or "{}"
                    logger.debug(f"Kie.ai формат, resultJson: {result_json}")
                    try:
                        result = json_lib.loads(result_json)
                        result_urls = result.get("resultUrls") or []
                        if result_urls:
                            url = result_urls[0]
                            logger.info(f"URL из Kie.ai resultUrls: {url}")
                    except json_lib.JSONDecodeError as e:
                        logger.error(f"Ошибка парсинга resultJson от Kie.ai: {e}")
                    
                    logger.info(f"Извлеченный URL: {url}")
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Ошибка при парсинге ответа: {}", exc)
                    try:
                        await query.edit_message_text("Готово, но не удалось разобрать ответ.")
                    except Exception:
                        await query.message.reply_text("Готово, но не удалось разобрать ответ.")
                    return

                caption = "<b>✅ Grok Imagine готово!</b>"
                # Параметры промпта - для Kie.ai они в param как JSON
                prompt = None
                
                # Получаем промпт из param (Kie.ai формат)
                param_str = record.get("param")
                if param_str:
                    try:
                        param_data = json_lib.loads(param_str)
                        input_data = param_data.get("input", {})
                        if isinstance(input_data, dict):
                            prompt = input_data.get("prompt")
                    except (json_lib.JSONDecodeError, TypeError):
                        pass
                
                if prompt:
                    caption += f"\n\n<b>Промпт:</b> {prompt}"

                try:
                    await query.edit_message_text("✅ Grok Imagine завершил генерацию.")
                except Exception:
                    # Если не удалось отредактировать, просто отправляем новое сообщение
                    pass
                
                if url:
                    try:
                        await query.message.reply_photo(
                            photo=url, caption=caption, parse_mode=ParseMode.HTML
                        )
                    except Exception as exc:
                        logger.exception("Ошибка при отправке фото: {}", exc)
                        await query.message.reply_text(
                            f"{caption}\n\n<b>URL изображения:</b> {url}",
                            parse_mode=ParseMode.HTML
                        )
                else:
                    await query.message.reply_text(caption, parse_mode=ParseMode.HTML)
            else:
                # Статус "running" или другой
                status_text = {
                    "running": "🔄 Генерируется",
                    "starting": "⏳ Запускается",
                    "processing": "⚙️ Обрабатывается"
                }.get(status, status)
                
                try:
                    await query.answer(
                        f"{status_text}. Попробуй проверить статус через несколько секунд.",
                        show_alert=True
                    )
                except Exception as exc:
                    logger.exception("Ошибка при ответе на callback: {}", exc)
                    try:
                        await query.message.reply_text(
                            f"Статус: {status_text}. Попробуй проверить позже."
                        )
                    except Exception:
                        pass
        
        elif data.startswith("veo_status:"):
            task_id = data.split(":", 1)[1]
            logger.info(f"Проверка статуса Veo 3.1 для task_id: {task_id}")
            
            try:
                await query.answer("Проверяю статус видео…")
            except Exception as exc:
                logger.exception("Ошибка при ответе на callback: {}", exc)
            
            try:
                if not self._veo:
                    raise RuntimeError("Kie.ai API недоступен для проверки статуса")
                
                status_data = await self._veo.get_video_status(task_id)
                logger.info(f"Статус от Kie.ai для {task_id}: {status_data}")
                
                code = status_data.get("code")
                if code != 200:
                    msg = status_data.get("msg", "Неизвестная ошибка")
                    await query.edit_message_text(
                        f"❌ Ошибка получения статуса: {msg}\n\n"
                        f"Task ID: {task_id}"
                    )
                    return
                
                data_response = status_data.get("data", {})
                status = data_response.get("status")
                
                if status == "completed" or status == "success":
                    video_url = data_response.get("videoUrl") or data_response.get("video_url") or data_response.get("url")
                    if not video_url:
                        videos = data_response.get("videos") or data_response.get("videoUrls") or []
                        if videos:
                            video_url = videos[0] if isinstance(videos, list) else videos
                    
                    if video_url:
                        caption = (
                            f"<b>✅ Veo 3.1 видео готово!</b>\n"
                            f"Task ID: <code>{task_id}</code>"
                        )
                        await query.edit_message_text("✅ Видео завершило генерацию.")
                        await query.message.reply_video(
                            video=video_url, caption=caption, parse_mode=ParseMode.HTML
                        )
                        await query.message.reply_text(
                            f"<b>Ссылка на видео:</b> {video_url}\n\n"
                            f"<b>Task ID:</b> <code>{task_id}</code>\n\n"
                            "Используй этот Task ID для расширения видео через кнопку \"Расширить видео Veo 3.1\".",
                            parse_mode=ParseMode.HTML,
                            disable_web_page_preview=True,
                        )
                    else:
                        await query.edit_message_text("✅ Видео готово, но URL не найден.")
                elif status == "failed" or status == "error":
                    error_msg = data_response.get("error") or data_response.get("message") or "Неизвестная ошибка"
                    await query.edit_message_text(
                        f"❌ Генерация видео завершилась с ошибкой: {error_msg}"
                    )
                else:
                    status_text = {
                        "running": "🔄 Генерируется",
                        "starting": "⏳ Запускается",
                        "processing": "⚙️ Обрабатывается"
                    }.get(status, status)
                    
                    await query.answer(
                        f"{status_text}. Попробуй проверить статус через несколько секунд.",
                        show_alert=True
                    )
                    
            except Exception as exc:  # noqa: BLE001
                logger.exception("Ошибка при получении статуса Veo: {}", exc)
                try:
                    await query.edit_message_text(
                        f"❌ Не удалось получить статус: {str(exc)}\n\n"
                        f"Task ID: {task_id}"
                    )
                except Exception:
                    await query.message.reply_text(
                        f"❌ Не удалось получить статус: {str(exc)}"
                    )
        elif data.startswith("flux_kontext_status:"):
            prediction_id = data.split(":", 1)[1]
            logger.info(f"Проверка статуса Flux Kontext Pro для prediction_id: {prediction_id}")
            
            try:
                await query.answer("Проверяю статус редактирования…")
            except Exception as exc:
                logger.exception("Ошибка при ответе на callback: {}", exc)
            
            try:
                if not self._flux_kontext:
                    raise RuntimeError("Replicate API недоступен для проверки статуса")
                
                status_data = await self._flux_kontext.fetch_status(prediction_id)
                logger.info(f"Статус от Replicate для {prediction_id}: {status_data}")
                
                status = status_data.get("status")
                
                if status == "succeeded":
                    output = status_data.get("output")
                    if not output:
                        await query.edit_message_text("✅ Редактирование завершено, но результат не найден.")
                        return
                    
                    # Output может быть списком URL или одним URL
                    if isinstance(output, list):
                        if not output:
                            await query.edit_message_text("✅ Редактирование завершено, но результат пуст.")
                            return
                        image_url = output[0]
                    else:
                        image_url = output
                    
                    caption = "<b>✅ Flux Kontext Pro: изображение отредактировано!</b>"
                    await query.edit_message_text("✅ Редактирование завершено.")
                    await query.message.reply_photo(
                        photo=image_url, caption=caption, parse_mode=ParseMode.HTML
                    )
                    await query.message.reply_text(
                        f"Вот ссылка на отредактированное изображение: {image_url}",
                        disable_web_page_preview=True,
                    )
                elif status == "failed":
                    error = status_data.get("error", "Неизвестная ошибка")
                    await query.edit_message_text(
                        f"❌ Редактирование завершилось с ошибкой: {error}"
                    )
                else:
                    status_text = {
                        "starting": "⏳ Запускается",
                        "processing": "⚙️ Обрабатывается",
                        "running": "🔄 Редактируется"
                    }.get(status, status)
                    
                    await query.answer(
                        f"{status_text}. Попробуй проверить статус через несколько секунд.",
                        show_alert=True
                    )
                    
            except Exception as exc:
                logger.exception("Ошибка при получении статуса Flux Kontext Pro: {}", exc)
                try:
                    await query.edit_message_text(
                        f"❌ Не удалось получить статус: {str(exc)}\n\n"
                        f"Prediction ID: {prediction_id}"
                    )
                except Exception:
                    await query.message.reply_text(
                        f"❌ Не удалось получить статус: {str(exc)}"
                    )
        elif data.startswith("sora2_status:"):
            task_id = data.split(":", 1)[1]
            logger.info(f"Проверка статуса Sora 2 для task_id: {task_id}")
            
            try:
                await query.answer("Проверяю статус видео…")
            except Exception as exc:
                logger.exception("Ошибка при ответе на callback: {}", exc)
            
            try:
                if not self._sora2:
                    raise RuntimeError("Kie.ai API недоступен для проверки статуса")
                
                status_data = await self._sora2.get_task_status(task_id)
                logger.info(f"Статус от Kie.ai для {task_id}: {status_data}")
                
                code = status_data.get("code")
                if code != 200:
                    msg = status_data.get("msg", "Неизвестная ошибка")
                    await query.edit_message_text(
                        f"❌ Ошибка получения статуса: {msg}\n\n"
                        f"Task ID: {task_id}"
                    )
                    return
                
                data_response = status_data.get("data", {})
                if not data_response:
                    data_response = status_data
                
                state = data_response.get("state")
                
                if state == "success":
                    result_json = data_response.get("resultJson")
                    if not result_json:
                        await query.edit_message_text("✅ Видео готово, но результат не найден.")
                        return
                    
                    try:
                        import json as json_lib
                        result = json_lib.loads(result_json)
                        result_urls = result.get("resultUrls", [])
                        if not result_urls:
                            await query.edit_message_text("✅ Видео готово, но URL не найден.")
                            return
                        
                        video_url = result_urls[0] if isinstance(result_urls, list) else result_urls
                        
                        caption = (
                            f"<b>✅ Sora 2 видео готово!</b>\n"
                            f"Task ID: <code>{task_id}</code>"
                        )
                        await query.edit_message_text("✅ Видео завершило генерацию.")
                        await query.message.reply_video(
                            video=video_url, caption=caption, parse_mode=ParseMode.HTML
                        )
                        await query.message.reply_text(
                            f"<b>Ссылка на видео:</b> {video_url}\n\n"
                            f"<b>Task ID:</b> <code>{task_id}</code>\n\n"
                            "Используй этот Task ID для ремикса видео через кнопку \"Sora 2 Remix\".",
                            parse_mode=ParseMode.HTML,
                            disable_web_page_preview=True,
                        )
                    except (json_lib.JSONDecodeError, TypeError) as e:
                        logger.error(f"Ошибка парсинга resultJson: {e}, resultJson: {result_json}")
                        await query.edit_message_text("✅ Видео готово, но не удалось разобрать результат.")
                elif state == "fail":
                    fail_msg = data_response.get("failMsg", "Неизвестная ошибка")
                    fail_code = data_response.get("failCode")
                    await query.edit_message_text(
                        f"❌ Генерация видео завершилась с ошибкой: {fail_msg}"
                        + (f" (код: {fail_code})" if fail_code else "")
                    )
                else:
                    status_text = {
                        "waiting": "⏳ Ожидание",
                        "processing": "⚙️ Обрабатывается",
                        "running": "🔄 Генерируется"
                    }.get(state, state)
                    
                    await query.answer(
                        f"{status_text}. Попробуй проверить статус через несколько секунд.",
                        show_alert=True
                    )
                    
            except Exception as exc:
                logger.exception("Ошибка при получении статуса Sora 2: {}", exc)
                try:
                    await query.edit_message_text(
                        f"❌ Не удалось получить статус: {str(exc)}\n\n"
                        f"Task ID: {task_id}"
                    )
                except Exception:
                    await query.message.reply_text(
                        f"❌ Не удалось получить статус: {str(exc)}"
                    )
        else:
            logger.warning(f"Получен неизвестный callback: {data}")
            try:
                await query.answer(f"Неизвестный callback: {data}", show_alert=True)
            except Exception:
                pass

    def _extract_param(self, text: str, param_name: str, allowed_values: list[str], default: str) -> str:
        """
        Извлекает параметр из текста промпта.
        Ищет паттерн `param_name: value` или `param_name=value` в тексте.
        
        Args:
            text: Текст промпта
            param_name: Имя параметра
            allowed_values: Список допустимых значений (если пуст, возвращает найденное значение)
            default: Значение по умолчанию
            
        Returns:
            Найденное значение или значение по умолчанию
        """
        # Ищем паттерн param_name: value или param_name=value
        pattern = rf"{param_name}\s*[:=]\s*([^\s,]+)"
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            if not allowed_values or value in allowed_values:
                return value
        return default

    async def _extract_image_urls(self, message, context: ContextTypes.DEFAULT_TYPE) -> list[str]:
        file_ids: list[str] = []

        if message.photo:
            # Берём самое большое фото
            file_ids.append(message.photo[-1].file_id)

        document = getattr(message, "document", None)
        if document and document.mime_type and document.mime_type.startswith("image/"):
            file_ids.append(document.file_id)

        urls: list[str] = []
        for file_id in file_ids:
            try:
                file = await context.bot.get_file(file_id)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed to fetch Telegram file meta: {}", exc)
                continue

            file_path = getattr(file, "file_path", None)
            suffix = ""
            if file_path:
                suffix = Path(file_path).suffix
            if not suffix:
                suffix = ".png"

            with tempfile.TemporaryDirectory() as tmpdir:
                temp_path = Path(tmpdir) / f"tg_image{len(urls)}{suffix}"
                try:
                    await file.download_to_drive(custom_path=str(temp_path))
                    uploaded_url = await self._fal.upload_file(temp_path)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Failed to process Telegram image: {}", exc)
                    continue

                urls.append(uploaded_url)

        return urls

    def _split_text_and_links(self, text: str) -> tuple[str, list[str]]:
        if not text:
            return "", []

        raw_urls = _URL_PATTERN.findall(text)
        urls = [_TRAILING_PUNCT.sub("", url) for url in raw_urls]
        cleaned = _URL_PATTERN.sub("", text)
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        cleaned = re.sub(r"^[,\s]+", "", cleaned).strip()
        return cleaned, [url for url in urls if url]

    def _separate_media_and_web_urls(self, urls: list[str]) -> tuple[dict[str, list[str] | str | None], list[str]]:
        """
        Разделяет URL на медиафайлы (изображения, видео, аудио) и веб-страницы.
        
        Args:
            urls: Список URL для разделения
            
        Returns:
            Кортеж из двух элементов:
            - Словарь с ключами "images", "videos", "audio" (списки URL или None)
            - Список URL веб-страниц
        """
        media_extensions = {
            "images": [".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg"],
            "videos": [".mp4", ".avi", ".mov", ".webm", ".mkv", ".flv", ".wmv"],
            "audio": [".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma"]
        }
        
        media_urls: dict[str, list[str] | str | None] = {
            "images": [],
            "videos": [],
            "audio": None
        }
        web_page_urls: list[str] = []
        
        for url in urls:
            url_lower = url.lower()
            is_media = False
            
            # Проверяем, является ли URL медиафайлом по расширению
            for media_type, extensions in media_extensions.items():
                if any(url_lower.endswith(ext) for ext in extensions):
                    if media_type == "audio":
                        # Для аудио сохраняем только один URL
                        media_urls["audio"] = url
                    else:
                        # Для изображений и видео добавляем в список
                        media_urls[media_type].append(url)  # type: ignore
                    is_media = True
                    break
            
            # Если не медиафайл, считаем веб-страницей
            if not is_media:
                web_page_urls.append(url)
        
        return media_urls, web_page_urls

    def _get_suno_upload_cover_next_step(self, context: ContextTypes.DEFAULT_TYPE) -> tuple[str, str]:
        """
        Определяет следующий шаг для режима Upload And Cover.
        
        Returns:
            tuple: (step_name, step_message) - название шага и сообщение для пользователя
        """
        audio_url = context.chat_data.get("suno_upload_cover_audio_url")
        model = context.chat_data.get("suno_upload_cover_model")
        style = context.chat_data.get("suno_upload_cover_style")
        title = context.chat_data.get("suno_upload_cover_title")
        instrumental = context.chat_data.get("suno_upload_cover_instrumental", False)
        text = context.chat_data.get("suno_upload_cover_text")
        
        # Шаг 1: Аудио файл
        if not audio_url:
            return (
                "audio",
                "<b>Шаг 1: Загрузите аудио файл</b>\n\n"
                "Отправьте аудио файл (не более 8 минут)."
            )
        
        # Шаг 2: Модель
        if not model:
            return (
                "model",
                "<b>Шаг 2: Выберите модель</b>\n\n"
                "Введите название модели:\n"
                "• V3_5\n"
                "• V4\n"
                "• V4_5\n"
                "• V4_5PLUS\n"
                "• V5"
            )
        
        # Шаг 3: Стили
        if not style:
            return (
                "style",
                "<b>Шаг 3: Укажите музыкальные стили</b>\n\n"
                "Введите стили музыки для кавера (например: Jazz, Classical, Electronic, Pop, Rock, Hip-hop)."
            )
        
        # Шаг 4: Название
        if not title:
            return (
                "title",
                "<b>Шаг 4: Введите название кавера</b>\n\n"
                "Напишите название для вашего кавера."
            )
        
        # Шаг 5: Текст или Instrumental
        if not instrumental and not text:
            return (
                "text_or_instrumental",
                "<b>Шаг 5: Текст или инструментальная версия</b>\n\n"
                "Выберите один из вариантов:\n"
                "• Введите текст песни (если нужна версия с вокалом)\n"
                "• Или напишите \"instrumental\" (если нужна инструментальная версия без слов)"
            )
        
        # Все обязательные параметры заполнены
        return (
            "ready",
            "<b>✅ Все обязательные параметры заполнены!</b>\n\n"
            "Вы можете дополнительно настроить:\n"
            "• Вокал (мужской/женский) - напишите \"вокал\"\n"
            "• Исключить стили - напишите \"исключить стили\"\n\n"
            "Или просто отправьте любое сообщение, чтобы запустить создание кавера с текущими параметрами."
        )

    async def _get_telegram_file_url(self, file_id: str, context: ContextTypes.DEFAULT_TYPE) -> str | None:
        """
        Получает публичный URL файла из Telegram.
        
        Args:
            file_id: ID файла в Telegram
            context: Контекст Telegram
            
        Returns:
            Публичный URL файла или None при ошибке
        """
        try:
            file = await context.bot.get_file(file_id)
            file_path = file.file_path
            if not file_path:
                logger.error(f"File path не найден для file_id: {file_id}")
                return None
            
            # Формируем публичный URL
            file_url = f"https://api.telegram.org/file/bot{settings.telegram_token}/{file_path}"
            logger.info(f"Публичный URL файла: {file_url}")
            return file_url
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ошибка получения URL файла из Telegram: {}", exc)
            return None

