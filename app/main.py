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


def create_app() -> tuple[Application, FalService, GrokServiceKie | None, QwenImageService | None, FluxReplicateService | None, FluxKontextService | None, VeoService | None, Sora2Service | None, GoogleSearchService | None, WeatherService | None, SunoService | None, NanaBananaProService | None, Gemini3ProService | None, OpenRouterService, SeedreamService | None, KlingService | None, WanService | None, HailuoService | None, SeedanceService | None, InstagramDownloaderService | None]:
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
    
    history_repository = HistoryRepository(limit=settings.context_messages)
    processor = MessageProcessor(
        openai_service, fal_service, grok_service_kie, qwen_image_service, flux_service, flux_kontext_service, veo_service, sora2_service, google_search_service, weather_service, suno_service, nana_banana_pro_service, gemini3_pro_service, openrouter_service, history_repository, seedream_service, kling_service, wan_service, hailuo_service, seedance_service, instagram_downloader_service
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

    return application, fal_service, grok_service_kie, qwen_image_service, flux_service, flux_kontext_service, veo_service, sora2_service, google_search_service, weather_service, suno_service, nana_banana_pro_service, gemini3_pro_service, openrouter_service, seedream_service, kling_service, wan_service, hailuo_service, seedance_service, instagram_downloader_service


def main() -> None:
    setup_logging()
    asyncio.run(init_db())
    application, fal_service, grok_service_kie, qwen_image_service, flux_service, flux_kontext_service, veo_service, sora2_service, google_search_service, weather_service, suno_service, nana_banana_pro_service, gemini3_pro_service, openrouter_service, seedream_service, kling_service, wan_service, hailuo_service, seedance_service, instagram_downloader_service = create_app()
    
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
        if grok_service_kie:
            asyncio.run(grok_service_kie.close())
        if qwen_image_service:
            asyncio.run(qwen_image_service.close())
        if flux_service:
            asyncio.run(flux_service.close())
        if flux_kontext_service:
            asyncio.run(flux_kontext_service.close())
        if veo_service:
            asyncio.run(veo_service.close())
        if sora2_service:
            asyncio.run(sora2_service.close())
        if google_search_service:
            asyncio.run(google_search_service.close())
        if weather_service:
            asyncio.run(weather_service.close())
        if suno_service:
            asyncio.run(suno_service.close())
        if nana_banana_pro_service:
            asyncio.run(nana_banana_pro_service.close())
        if gemini3_pro_service:
            asyncio.run(gemini3_pro_service.close())
        if seedream_service:
            asyncio.run(seedream_service.close())
        if kling_service:
            asyncio.run(kling_service.close())
        if wan_service:
            asyncio.run(wan_service.close())
        if hailuo_service:
            asyncio.run(hailuo_service.close())
        if seedance_service:
            asyncio.run(seedance_service.close())
        if instagram_downloader_service:
            asyncio.run(instagram_downloader_service.close())
        asyncio.run(openrouter_service.close())


if __name__ == "__main__":
    main()

