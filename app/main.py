from __future__ import annotations

import asyncio

from loguru import logger
from telegram import BotCommand
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from .config import settings
from .logging_config import setup_logging
from .services.fal_service import FalService
from .services.openai_service import OpenAIService
from .services.grok_service_kie import GrokServiceKie
from .services.qwen_image_service import QwenImageService
from .services.flux_replicate_service import FluxReplicateService
from .services.flux_kontext_service import FluxKontextService
from .services.veo_service import VeoService
from .services.sora2_service import Sora2Service
from .services.google_search_service import GoogleSearchService
from .services.weather_service import WeatherService
from .services.suno_service import SunoService
from .services.nana_banana_pro_service import NanaBananaProService
from .services.gemini3_pro_service import Gemini3ProService
from .services.seedream_service import SeedreamService
from .services.kling_service import KlingService
from .services.wan_service import WanService
from .services.hailuo_service import HailuoService
from .services.seedance_service import SeedanceService
from .services.openrouter_service import OpenRouterService
from .services.instagram_downloader_service import InstagramDownloaderService
from .services.telegram_downloader_service import TelegramDownloaderService
from .services.youtube_downloader_service import YouTubeDownloaderService
from .services.yandex_gpt_service import YandexGPTService
from .services.ideogram_service import IdeogramService
from .storage.database import init_db
from .storage.history_repository import HistoryRepository
from .telegram_handlers.commands import help_command, start
from .telegram_handlers.message_handlers import MessageProcessor


async def register_bot_commands(application: Application) -> None:
    await application.bot.set_my_commands(
        [
            BotCommand("start", "Запустить диалог и показать главное меню"),
            BotCommand("help", "Как пользоваться ботом"),
        ]
    )


def create_app() -> tuple[Application, FalService, GrokServiceKie | None, QwenImageService | None, FluxReplicateService | None, FluxKontextService | None, VeoService | None, Sora2Service | None, GoogleSearchService | None, WeatherService | None, SunoService | None, NanaBananaProService | None, Gemini3ProService | None, OpenRouterService, SeedreamService | None, KlingService | None, WanService | None, HailuoService | None, SeedanceService | None, InstagramDownloaderService | None, TelegramDownloaderService, YouTubeDownloaderService | None, YandexGPTService | None, IdeogramService | None]:
    application = (
        ApplicationBuilder()
        .token(settings.telegram_token)
        .concurrent_updates(True)
        .post_init(register_bot_commands)
        .build()
    )

    openai_service = OpenAIService()
    fal_service = FalService()
    
    # Инициализируем сервисы Kie.ai
    grok_service_kie = None
    qwen_image_service = None
    veo_service = None
    sora2_service = None
    seedream_service = None
    kling_service = None
    wan_service = None
    hailuo_service = None
    seedance_service = None
    suno_service = None
    nana_banana_pro_service = None
    gemini3_pro_service = None
    
    try:
        if settings.kie_api_key:
            grok_service_kie = GrokServiceKie()
            logger.info("GrokServiceKie (Kie.ai) инициализирован")
            
            qwen_image_service = QwenImageService()
            logger.info("QwenImageService (Kie.ai) инициализирован")
            
            veo_service = VeoService()
            logger.info("VeoService (Kie.ai) инициализирован")
            
            sora2_service = Sora2Service()
            logger.info("Sora2Service (Kie.ai) инициализирован")

            seedream_service = SeedreamService()
            logger.info("SeedreamService (Kie.ai) инициализирован")

            kling_service = KlingService()
            logger.info("KlingService (Kie.ai) инициализирован")

            wan_service = WanService()
            logger.info("WanService (Kie.ai) инициализирован")

            hailuo_service = HailuoService()
            logger.info("HailuoService (Kie.ai) инициализирован")

            seedance_service = SeedanceService()
            logger.info("SeedanceService (Kie.ai) инициализирован")
            
            suno_service = SunoService()
            logger.info("SunoService (Kie.ai) инициализирован")

            nana_banana_pro_service = NanaBananaProService()
            logger.info("NanaBananaProService (Kie.ai) инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать сервисы Kie.ai: {e}")
    
    # Инициализируем сервис Gemini 3 Pro через Replicate
    try:
        if settings.replicate_api_key:
            gemini3_pro_service = Gemini3ProService(openai_service=openai_service)
            logger.info("Gemini3ProService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать Gemini3ProService: {e}")
    
    if not gemini3_pro_service:
        logger.warning("Replicate API недоступен. Gemini 3 Pro будет недоступен.")
    
    if not grok_service_kie:
        logger.warning("Kie.ai API недоступен. Grok Imagine будет недоступен.")
    if not qwen_image_service:
        logger.warning("Kie.ai API недоступен. Qwen Image будет недоступен.")
    if not veo_service:
        logger.warning("Kie.ai API недоступен. Veo 3.1 будет недоступен.")
    if not sora2_service:
        logger.warning("Kie.ai API недоступен. Sora 2 будет недоступен.")
    if not seedream_service:
        logger.warning("Kie.ai API недоступен. Seedream V4 будет недоступен.")
    if not kling_service:
        logger.warning("Kie.ai API недоступен. Kling 2.5 Turbo будет недоступен.")
    if not wan_service:
        logger.warning("Kie.ai API недоступен. WAN 2.5 будет недоступен.")
    if not hailuo_service:
        logger.warning("Kie.ai API недоступен. Hailuo 2.3 будет недоступен.")
    if not seedance_service:
        logger.warning("Kie.ai API недоступен. Seedance V1 будет недоступен.")
    if not suno_service:
        logger.warning("Kie.ai API недоступен. Suno будет недоступен.")
    if not nana_banana_pro_service:
        logger.warning("Kie.ai API недоступен. Nana Banana Pro будет недоступен.")
    
    ideogram_service = None
    try:
        if settings.kie_api_key:
            ideogram_service = IdeogramService()
            logger.info("IdeogramService (Kie.ai) инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать IdeogramService: {e}")
    
    if not ideogram_service:
        logger.warning("Kie.ai API недоступен. Ideogram V3 будет недоступен.")
    
    # Инициализируем сервис Flux через Replicate
    flux_service = None
    try:
        if settings.replicate_api_key:
            flux_service = FluxReplicateService()
            logger.info("FluxReplicateService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать FluxReplicateService: {e}")
    
    if not flux_service:
        logger.warning("Replicate API недоступен. Flux 1.1 Pro будет недоступен.")
    
    # Инициализируем сервис Flux Kontext Pro через Replicate
    flux_kontext_service = None
    try:
        if settings.replicate_api_key:
            flux_kontext_service = FluxKontextService()
            logger.info("FluxKontextService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать FluxKontextService: {e}")
    
    if not flux_kontext_service:
        logger.warning("Replicate API недоступен. Flux Kontext Pro будет недоступен.")
    
    # Инициализируем сервис Google Search
    google_search_service = None
    try:
        if settings.google_api_key and settings.google_search_engine_id:
            google_search_service = GoogleSearchService()
            logger.info("GoogleSearchService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать GoogleSearchService: {e}")
    
    if not google_search_service:
        logger.warning("Google Search API недоступен. Поиск в интернете будет недоступен.")
    
    # Инициализируем сервис погоды
    weather_service = None
    try:
        if settings.weather_api_key:
            weather_service = WeatherService()
            logger.info("WeatherService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать WeatherService: {e}")
    
    if not weather_service:
        logger.warning("Weather API недоступен. Прогноз погоды будет недоступен.")
    
    openrouter_service = OpenRouterService()
    
    # Инициализируем Instagram Downloader Service
    instagram_downloader_service = None
    try:
        instagram_downloader_service = InstagramDownloaderService()
        logger.info("InstagramDownloaderService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать InstagramDownloaderService: {e}")
    
    if not instagram_downloader_service:
        logger.warning("Instagram Downloader будет недоступен.")
    
    # Инициализируем Telegram Downloader Service
    telegram_downloader_service = TelegramDownloaderService()
    logger.info("TelegramDownloaderService инициализирован")
    
    # Инициализируем YouTube Downloader Service
    youtube_downloader_service = None
    try:
        youtube_downloader_service = YouTubeDownloaderService()
        logger.info("YouTubeDownloaderService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать YouTubeDownloaderService: {e}")
    
    if not youtube_downloader_service:
        logger.warning("YouTube Downloader будет недоступен.")
    
    # Инициализируем Yandex GPT Service
    yandex_gpt_service = None
    try:
        if settings.yandex_api_key and settings.yandex_folder_id:
            yandex_gpt_service = YandexGPTService()
            logger.info("YandexGPTService инициализирован")
    except Exception as e:
        logger.warning(f"Не удалось инициализировать YandexGPTService: {e}")
    
    if not yandex_gpt_service:
        logger.warning("Yandex GPT API недоступен. Yandex GPT будет недоступен.")
    
    history_repository = HistoryRepository(limit=settings.context_messages)
    processor = MessageProcessor(
        openai_service, fal_service, grok_service_kie, qwen_image_service, flux_service, flux_kontext_service, veo_service, sora2_service, google_search_service, weather_service, suno_service, nana_banana_pro_service, gemini3_pro_service, openrouter_service, history_repository, seedream_service, kling_service, wan_service, hailuo_service, seedance_service, instagram_downloader_service, telegram_downloader_service, youtube_downloader_service, yandex_gpt_service, ideogram_service
    )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    # CallbackQueryHandler должен быть зарегистрирован ДО MessageHandler
    application.add_handler(CallbackQueryHandler(processor.handle_callback, block=True))
    # MessageHandler обрабатывает только сообщения, но не callback_query
    # CallbackQueryHandler уже зарегистрирован выше и будет обрабатывать callback первым
    application.add_handler(
        MessageHandler(
            filters.TEXT | filters.VOICE | filters.AUDIO | filters.PHOTO | filters.Document.IMAGE,
            processor.handle_message,
            block=False,
        )
    )

    return application, fal_service, grok_service_kie, qwen_image_service, flux_service, flux_kontext_service, veo_service, sora2_service, google_search_service, weather_service, suno_service, nana_banana_pro_service, gemini3_pro_service, openrouter_service, seedream_service, kling_service, wan_service, hailuo_service, seedance_service, instagram_downloader_service, telegram_downloader_service, youtube_downloader_service, yandex_gpt_service, ideogram_service


def main() -> None:
    setup_logging()
    asyncio.run(init_db())
    application, fal_service, grok_service_kie, qwen_image_service, flux_service, flux_kontext_service, veo_service, sora2_service, google_search_service, weather_service, suno_service, nana_banana_pro_service, gemini3_pro_service, openrouter_service, seedream_service, kling_service, wan_service, hailuo_service, seedance_service, instagram_downloader_service, telegram_downloader_service, youtube_downloader_service, yandex_gpt_service, ideogram_service = create_app()
    
    logger.info("Starting MegaBot...")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        # Запускаем polling с явными параметрами
        application.run_polling(
            stop_signals=None,
            drop_pending_updates=True,  # Игнорируем старые обновления
            allowed_updates=["message", "callback_query"]  # Явно указываем, что нужны callback_query
        )
    finally:
        loop.close()
        asyncio.run(fal_service.close())
        # Закрываем все сервисы, игнорируя ошибки закрытого event loop
        def safe_close(service, service_name: str = ""):
            try:
                asyncio.run(service.close())
            except RuntimeError as e:
                if "Event loop is closed" in str(e):
                    logger.debug(f"Event loop уже закрыт, пропускаем закрытие {service_name}")
                else:
                    logger.warning(f"Ошибка при закрытии {service_name}: {e}")
            except Exception as e:
                logger.warning(f"Ошибка при закрытии {service_name}: {e}")
        
        if grok_service_kie:
            safe_close(grok_service_kie, "grok_service_kie")
        if qwen_image_service:
            safe_close(qwen_image_service, "qwen_image_service")
        if flux_service:
            safe_close(flux_service, "flux_service")
        if flux_kontext_service:
            safe_close(flux_kontext_service, "flux_kontext_service")
        if veo_service:
            safe_close(veo_service, "veo_service")
        if sora2_service:
            safe_close(sora2_service, "sora2_service")
        if google_search_service:
            safe_close(google_search_service, "google_search_service")
        if weather_service:
            safe_close(weather_service, "weather_service")
        if suno_service:
            safe_close(suno_service, "suno_service")
        if nana_banana_pro_service:
            safe_close(nana_banana_pro_service, "nana_banana_pro_service")
        if gemini3_pro_service:
            safe_close(gemini3_pro_service, "gemini3_pro_service")
        if seedream_service:
            safe_close(seedream_service, "seedream_service")
        if kling_service:
            safe_close(kling_service, "kling_service")
        if wan_service:
            safe_close(wan_service, "wan_service")
        if hailuo_service:
            safe_close(hailuo_service, "hailuo_service")
        if seedance_service:
            safe_close(seedance_service, "seedance_service")
        if instagram_downloader_service:
            safe_close(instagram_downloader_service, "instagram_downloader_service")
        if telegram_downloader_service:
            safe_close(telegram_downloader_service, "telegram_downloader_service")
        if youtube_downloader_service:
            safe_close(youtube_downloader_service, "youtube_downloader_service")
        if yandex_gpt_service:
            safe_close(yandex_gpt_service, "yandex_gpt_service")
        if ideogram_service:
            safe_close(ideogram_service, "ideogram_service")
        safe_close(openrouter_service, "openrouter_service")


if __name__ == "__main__":
    main()

