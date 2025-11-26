from pathlib import Path
from pydantic import BaseModel
from dotenv import load_dotenv
import os

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)


class Settings(BaseModel):
    telegram_token: str
    openai_api_key: str
    fal_key: str
    replicate_api_key: str
    kie_api_key: str = ""  # Опциональный, для Kie.ai
    comet_api_key: str = ""  # Опциональный, для CometAPI (Flux 1.1 Pro)
    openrouter_api_key: str
    google_api_key: str = ""  # Опциональный, для Google Custom Search API
    google_search_engine_id: str = ""  # Опциональный, для Google Custom Search API
    weather_api_key: str = ""  # Опциональный, для OpenWeatherMap API
    yandex_api_key: str = ""  # Опциональный, для Yandex GPT API
    yandex_folder_id: str = ""  # Опциональный, для Yandex GPT API
    database_url: str = "sqlite+aiosqlite:///./megabot.db"
    logs_path: Path = BASE_DIR / "logs" / "megabot.log"
    whisper_model: str = "base"
    default_image_format: str = "png"
    default_aspect_ratio: str = "1:1"
    context_messages: int = 20


settings = Settings(
    telegram_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
    openai_api_key=os.getenv("OPENAI_API_KEY", ""),
    fal_key=os.getenv("FAL_KEY", ""),
    replicate_api_key=os.getenv("REPLICATE_API_KEY", ""),
    kie_api_key=os.getenv("KIE_API_KEY", ""),
    comet_api_key=os.getenv("COMET_API_KEY", ""),
    openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
    google_api_key=os.getenv("GOOGLE_API_KEY", ""),
    google_search_engine_id=os.getenv("GOOGLE_SEARCH_ENGINE_ID", ""),
    weather_api_key=os.getenv("WEATHER_API_KEY", ""),
    yandex_api_key=os.getenv("YANDEX_API_KEY", ""),
    yandex_folder_id=os.getenv("YANDEX_FOLDER_ID", ""),
    database_url=os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./megabot.db"),
)

