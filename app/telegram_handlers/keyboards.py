from __future__ import annotations

from telegram import ReplyKeyboardMarkup


def get_main_menu() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Промпты", "Изображения", "Видео"],
            ["Аудио", "Транскрибация", "Поиск в интернете"],
            ["Погода", "Посты в соцсетях", "Статьи"],
            ["Gemini-3-PRO + Nana Banana PRO", "Yandex GPT"],
            ["Другое"],
        ],
        resize_keyboard=True,
    )


def get_image_menu() -> ReplyKeyboardMarkup:
    """Главное меню изображений с категориями"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Nana Banana (Simple)", "GPT Image 1"],
            ["Grok Imagine", "Qwen Image"],
            ["Flux", "Seedream"],
            ["Ideogram V3"],
            ["Назад в меню"],
        ],
        resize_keyboard=True,
    )


def get_gemini_nana_menu() -> ReplyKeyboardMarkup:
    """Меню Gemini-3-PRO + Nana Banana PRO"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Gemini-3-PRO", "Nana Banana PRO"],
            ["Назад в меню"],
        ],
        resize_keyboard=True,
    )


def get_nana_banana_simple_menu() -> ReplyKeyboardMarkup:
    """Меню Nana Banana Simple"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Nana Banana (text-to-image)", "Nana Banana (image-to-image)"],
            ["Вернуться назад"],
        ],
        resize_keyboard=True,
    )


def get_gpt_image_menu() -> ReplyKeyboardMarkup:
    """Меню GPT Image 1"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["GPT Image 1 (text-to-image)", "GPT Image 1 (edit)"],
            ["Назад к изображениям"],
        ],
        resize_keyboard=True,
    )


def get_grok_imagine_menu() -> ReplyKeyboardMarkup:
    """Меню Grok Imagine"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Grok Imagine (text-to-image)", "Grok Upscale"],
            ["Назад к изображениям"],
        ],
        resize_keyboard=True,
    )


def get_qwen_image_menu() -> ReplyKeyboardMarkup:
    """Меню Qwen Image"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Qwen Image (text-to-image)", "Qwen Image (image-to-image)"],
            ["Назад к изображениям"],
        ],
        resize_keyboard=True,
    )


def get_flux_menu() -> ReplyKeyboardMarkup:
    """Меню Flux с моделями Flux 1.1 и FLUX Kontext apps"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Flux 1.1 Pro (text-to-image)", "Flux Kontext Pro (edit image)"],
            ["Flux Change Haircut", "Flux Portrait Series"],
            ["Flux Iconic Locations", "Flux Multi Image"],
            ["Flux Impossible Scenarios", "Flux Cartoonify"],
            ["Flux Text Removal", "Flux Restore Image"],
            ["Назад к изображениям"],
        ],
        resize_keyboard=True,
    )


def get_seedream_menu() -> ReplyKeyboardMarkup:
    """Меню Seedream V4"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Seedream V4 (text-to-image)", "Seedream V4 (edit)"],
            ["Назад к изображениям"],
        ],
        resize_keyboard=True,
    )


def get_prompts_menu() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Создать промпт для изображения или видео"],
            ["Создать промпт для Grok Image"],
            ["Назад в меню"],
        ],
        resize_keyboard=True,
    )


def get_video_menu() -> ReplyKeyboardMarkup:
    """Главное меню видео с категориями"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["VEO 3.1", "SORA2"],
            ["Kling 2.5 Turbo", "WAN 2.5"],
            ["Hailuo 2.3", "Seedance V1"],
            ["Grok Imagine", "Назад в меню"],
        ],
        resize_keyboard=True,
    )


def get_veo_menu() -> ReplyKeyboardMarkup:
    """Меню Veo 3.1"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Veo 3.1 Fast (text-to-video)", "Veo 3.1 Quality (text-to-video)"],
            ["Veo 3.1 Fast (image-to-video)", "Veo 3.1 Quality (image-to-video)"],
            ["Veo 3.1 Fast (2 images transition)", "Veo 3.1 Fast (reference video)"],
            ["Расширить видео Veo 3.1", "Назад к видео"],
        ],
        resize_keyboard=True,
    )


def get_kling_menu() -> ReplyKeyboardMarkup:
    """Меню Kling 2.5 Turbo"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Kling 2.5 (text-to-video)", "Kling 2.5 (image-to-video)"],
            ["Назад к видео"],
        ],
        resize_keyboard=True,
    )


def get_wan_menu() -> ReplyKeyboardMarkup:
    """Меню WAN 2.5"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["WAN 2.5 (text-to-video)", "WAN 2.5 (image-to-video)"],
            ["Назад к видео"],
        ],
        resize_keyboard=True,
    )


def get_hailuo_menu() -> ReplyKeyboardMarkup:
    """Меню Hailuo 2.3"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Hailuo 2.3 (image-to-video standard)", "Hailuo 2.3 (image-to-video pro)"],
            ["Назад к видео"],
        ],
        resize_keyboard=True,
    )


def get_seedance_menu() -> ReplyKeyboardMarkup:
    """Меню Seedance V1"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Seedance V1 Lite (text-to-video)", "Seedance V1 Pro (text-to-video)"],
            ["Seedance V1 Lite (image-to-video)", "Seedance V1 Pro (image-to-video)"],
            ["Seedance V1 Pro Fast (image-to-video)"],
            ["Назад к видео"],
        ],
        resize_keyboard=True,
    )


def get_sora2_menu() -> ReplyKeyboardMarkup:
    """Меню Sora 2"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Sora 2 (text-to-video)", "Sora 2 (image-to-video)"],
            ["Sora 2 Pro (text-to-video)", "Sora 2 Pro (image-to-video)"],
            ["Sora 2 Remix", "Sora 2 Storyboard"],
            ["Назад к видео"],
        ],
        resize_keyboard=True,
    )


def get_grok_video_menu() -> ReplyKeyboardMarkup:
    """Меню Grok Imagine Video"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Grok Imagine (text-to-video)", "Grok Imagine (image-to-video)"],
            ["Назад к видео"],
        ],
        resize_keyboard=True,
    )


def get_search_menu() -> ReplyKeyboardMarkup:
    """Меню поиска в интернете"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Поиск Google"],
            ["Назад в меню"],
        ],
        resize_keyboard=True,
    )


def get_audio_menu() -> ReplyKeyboardMarkup:
    """Главное меню аудио"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Suno"],
            ["Назад в меню"],
        ],
        resize_keyboard=True,
    )


def get_suno_menu() -> ReplyKeyboardMarkup:
    """Меню Suno"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Simple", "Custom"],
            ["Upload And Cover"],
            ["Вернуться назад"],
        ],
        resize_keyboard=True,
    )


def get_suno_simple_menu() -> ReplyKeyboardMarkup:
    """Меню Simple режима Suno"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Выбрать модель", "Instrumental"],
            ["Вернуться назад"],
        ],
        resize_keyboard=True,
    )


def get_suno_model_menu() -> ReplyKeyboardMarkup:
    """Меню выбора модели Suno"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["V3_5", "V4"],
            ["V4_5", "V4_5PLUS"],
            ["V5"],
            ["Вернуться назад"],
        ],
        resize_keyboard=True,
    )


def get_suno_custom_menu() -> ReplyKeyboardMarkup:
    """Меню Custom режима Suno"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Выбрать модель", "Текст"],
            ["Название", "Стили"],
            ["Вокал", "Исключить стили"],
            ["Вернуться назад"],
        ],
        resize_keyboard=True,
    )


def get_suno_vocal_menu() -> ReplyKeyboardMarkup:
    """Меню выбора вокала для Custom режима"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Мужской", "Женский"],
            ["Вернуться назад"],
        ],
        resize_keyboard=True,
    )


def get_suno_upload_cover_menu() -> ReplyKeyboardMarkup:
    """Меню Upload And Cover Audio"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Выбрать модель", "Стили"],
            ["Название", "Вокал"],
            ["Текст (если не instrumental)", "Instrumental"],
            ["Исключить стили", "Вернуться назад"],
        ],
        resize_keyboard=True,
    )


def get_social_media_menu() -> ReplyKeyboardMarkup:
    """Меню скачивания постов из соцсетей"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["Instagram", "Telegram", "YouTube"],
            ["Назад в меню"],
        ],
        resize_keyboard=True,
    )


def get_ideogram_menu() -> ReplyKeyboardMarkup:
    """Меню Ideogram V3"""
    return ReplyKeyboardMarkup(
        keyboard=[
            ["text-to-image", "редактирование"],
            ["создать AI-персонаж", "изменить AI-персонаж"],
            ["ремикс AI-персонажа"],
            ["Назад к изображениям"],
        ],
        resize_keyboard=True,
    )

