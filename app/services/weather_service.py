"""Сервис для получения прогноза погоды"""
from __future__ import annotations

import datetime
from collections import defaultdict
from typing import Optional

import httpx
from loguru import logger

from ..config import settings


class WeatherService:
    """Сервис для получения прогноза погоды через OpenWeatherMap API"""
    BASE_URL = "https://api.openweathermap.org/data/2.5"
    
    # Эмодзи для описания погоды
    WEATHER_EMOJIS = {
        "clear sky": "☀️",
        "few clouds": "🌤️",
        "scattered clouds": "⛅",
        "broken clouds": "☁️",
        "shower rain": "🌦️",
        "rain": "🌧️",
        "thunderstorm": "⛈️",
        "snow": "❄️",
        "mist": "🌫️",
        "fog": "🌫️",
        "overcast clouds": "☁️",
    }

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.weather_api_key
        if not self._api_key:
            raise RuntimeError("Weather API key (WEATHER_API_KEY) не задан.")
        
        # Логируем первые 10 символов ключа для отладки (безопасно)
        logger.info(f"WeatherService инициализирован с API ключом: {self._api_key[:10]}...")
        
        self._client = httpx.AsyncClient(timeout=30)
        logger.info("WeatherService инициализирован")

    async def close(self) -> None:
        """Закрытие HTTP клиента"""
        await self._client.aclose()

    async def get_current_weather(
        self,
        city: str,
        units: str = "metric",
        lang: str = "ru",
    ) -> dict:
        """
        Получает текущую погоду для указанного города.
        
        Args:
            city: Название города (например, "Moscow" или "Москва")
            units: Единицы измерения (metric, imperial, kelvin). По умолчанию metric
            lang: Язык ответа (ru, en и т.д.). По умолчанию ru
            
        Returns:
            Словарь с данными о погоде:
            - city: Название города
            - country: Страна
            - temperature: Температура
            - feels_like: Ощущается как
            - description: Описание погоды
            - humidity: Влажность (%)
            - pressure: Давление (мм рт.ст.)
            - wind_speed: Скорость ветра (м/с)
            - wind_direction: Направление ветра
            - visibility: Видимость (км)
            - clouds: Облачность (%)
            - sunrise: Время восхода солнца
            - sunset: Время захода солнца
            - emoji: Эмодзи погоды
            
        Raises:
            RuntimeError: При ошибке получения погоды
        """
        url = f"{self.BASE_URL}/weather"
        params = {
            "q": city,
            "APPID": self._api_key,  # OpenWeatherMap требует APPID (заглавными)
            "units": units,
            "lang": lang,
        }
        
        logger.info(f"Запрос погоды для города: {city}")
        logger.debug(f"Параметры запроса: q={city}, APPID={self._api_key[:10]}..., units={units}, lang={lang}")
        
        try:
            response = await self._client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            logger.debug(f"Ответ OpenWeatherMap API: {data}")
            
            # Извлекаем данные
            weather_main = data.get("main", {})
            weather_desc = data.get("weather", [{}])[0]
            wind = data.get("wind", {})
            clouds = data.get("clouds", {})
            sys_data = data.get("sys", {})
            
            # Получаем эмодзи для погоды
            description = weather_desc.get("description", "").lower()
            emoji = self.WEATHER_EMOJIS.get(description, "🌡️")
            for key in self.WEATHER_EMOJIS:
                if key in description:
                    emoji = self.WEATHER_EMOJIS[key]
                    break
            
            # Направление ветра
            wind_deg = wind.get("deg", 0)
            wind_direction = self._get_wind_direction(wind_deg)
            
            # Время восхода и захода
            sunrise = datetime.datetime.fromtimestamp(sys_data.get("sunrise", 0))
            sunset = datetime.datetime.fromtimestamp(sys_data.get("sunset", 0))
            
            result = {
                "city": data.get("name", city),
                "country": sys_data.get("country", ""),
                "temperature": round(weather_main.get("temp", 0)),
                "feels_like": round(weather_main.get("feels_like", 0)),
                "description": weather_desc.get("description", "").capitalize(),
                "humidity": weather_main.get("humidity", 0),
                "pressure": round(weather_main.get("pressure", 0) * 0.750062),  # Конвертация в мм рт.ст.
                "wind_speed": round(wind.get("speed", 0), 1),
                "wind_direction": wind_direction,
                "visibility": round(data.get("visibility", 0) / 1000, 1) if data.get("visibility") else None,
                "clouds": clouds.get("all", 0),
                "sunrise": sunrise.strftime("%H:%M"),
                "sunset": sunset.strftime("%H:%M"),
                "emoji": emoji,
                "coord": data.get("coord", {}),
            }
            
            logger.info(f"Погода получена: {result['city']}, {result['temperature']}°C")
            return result
            
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text if exc.response else "Нет ответа"
            logger.error(f"HTTP ошибка OpenWeatherMap API {exc.response.status_code}: {error_text}")
            
            if exc.response.status_code == 404:
                raise RuntimeError(f"Город '{city}' не найден. Проверьте правильность написания.")
            elif exc.response.status_code == 401:
                raise RuntimeError("Неверный API ключ OpenWeatherMap. Проверьте WEATHER_API_KEY.")
            else:
                try:
                    error_data = exc.response.json()
                    error_message = error_data.get("message", error_text)
                except Exception:
                    error_message = error_text
                raise RuntimeError(f"Ошибка OpenWeatherMap API: {error_message}") from exc
        except httpx.RequestError as exc:
            logger.exception("Ошибка запроса к OpenWeatherMap API: {}", exc)
            raise RuntimeError(f"Ошибка подключения к OpenWeatherMap API: {exc}") from exc
        except Exception as exc:
            logger.exception("Неожиданная ошибка OpenWeatherMap API: {}", exc)
            raise RuntimeError(f"Неожиданная ошибка OpenWeatherMap API: {exc}") from exc

    async def get_forecast(
        self,
        city: str,
        days: int = 5,
        units: str = "metric",
        lang: str = "ru",
    ) -> list[dict]:
        """
        Получает прогноз погоды на несколько дней.
        
        Args:
            city: Название города
            days: Количество дней прогноза (1-5, по умолчанию 5)
            units: Единицы измерения (metric, imperial, kelvin)
            lang: Язык ответа
            
        Returns:
            Список словарей с прогнозом на каждый день
        """
        url = f"{self.BASE_URL}/forecast"
        params = {
            "q": city,
            "APPID": self._api_key,  # OpenWeatherMap требует APPID (заглавными)
            "units": units,
            "lang": lang,
            "cnt": days * 8,  # 8 прогнозов в день (каждые 3 часа)
        }
        
        logger.info(f"Запрос прогноза погоды для города: {city}, дней: {days}")
        logger.debug(f"Параметры запроса: q={city}, APPID={self._api_key[:10]}..., units={units}, lang={lang}, cnt={days * 8}")
        
        try:
            response = await self._client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            # Группируем прогнозы по дням
            forecasts_by_day = defaultdict(list)
            
            for item in data.get("list", []):
                dt = datetime.datetime.fromtimestamp(item.get("dt", 0))
                day_key = dt.date()
                forecasts_by_day[day_key].append(item)
            
            # Берем прогнозы на указанное количество дней
            sorted_days = sorted(forecasts_by_day.keys())[:days]
            result = []
            
            for day in sorted_days:
                day_forecasts = forecasts_by_day[day]
                # Берем прогноз на полдень или ближайший к нему
                main_forecast = min(day_forecasts, key=lambda x: abs(x.get("dt", 0) % 86400 - 43200))
                
                weather_main = main_forecast.get("main", {})
                weather_desc = main_forecast.get("weather", [{}])[0]
                wind = main_forecast.get("wind", {})
                
                description = weather_desc.get("description", "").lower()
                emoji = self.WEATHER_EMOJIS.get(description, "🌡️")
                for key in self.WEATHER_EMOJIS:
                    if key in description:
                        emoji = self.WEATHER_EMOJIS[key]
                        break
                
                result.append({
                    "date": day.strftime("%d.%m.%Y"),
                    "day_name": self._get_day_name(day.weekday()),
                    "temperature": round(weather_main.get("temp", 0)),
                    "feels_like": round(weather_main.get("feels_like", 0)),
                    "description": weather_desc.get("description", "").capitalize(),
                    "humidity": weather_main.get("humidity", 0),
                    "wind_speed": round(wind.get("speed", 0), 1),
                    "wind_direction": self._get_wind_direction(wind.get("deg", 0)),
                    "clouds": main_forecast.get("clouds", {}).get("all", 0),
                    "emoji": emoji,
                })
            
            logger.info(f"Получен прогноз на {len(result)} дней")
            return result
            
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise RuntimeError(f"Город '{city}' не найден. Проверьте правильность написания.")
            elif exc.response.status_code == 401:
                error_detail = ""
                try:
                    error_data = exc.response.json()
                    error_message = error_data.get("message", "")
                    error_detail = f"\n\nДетали: {error_message}"
                except Exception:
                    pass
                raise RuntimeError(
                    f"Неверный API ключ OpenWeatherMap или ключ не активирован.{error_detail}\n\n"
                    "Проверьте:\n"
                    "1. Правильность ключа в .env файле\n"
                    "2. Подтвердили ли вы email после создания ключа\n"
                    "3. Подождите 10-15 минут после активации ключа"
                )
            else:
                error_text = exc.response.text if exc.response else "Нет ответа"
                raise RuntimeError(f"Ошибка получения прогноза: {error_text}") from exc
        except Exception as exc:
            logger.exception("Ошибка получения прогноза: {}", exc)
            raise RuntimeError(f"Ошибка получения прогноза: {exc}") from exc

    def _get_wind_direction(self, degrees: float) -> str:
        """Преобразует градусы в направление ветра"""
        directions = ["С", "СВ", "В", "ЮВ", "Ю", "ЮЗ", "З", "СЗ"]
        index = round(degrees / 45) % 8
        return directions[index]

    def _get_day_name(self, weekday: int) -> str:
        """Возвращает название дня недели на русском"""
        days = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
        return days[weekday]

    def format_weather_message(self, weather_data: dict) -> str:
        """Форматирует данные о погоде в читаемое сообщение"""
        message = f"""{weather_data['emoji']} <b>Погода в {weather_data['city']}</b>
{weather_data.get('country', '') and f"🌍 Страна: {weather_data['country']}" or ''}

🌡️ <b>Температура:</b> {weather_data['temperature']}°C
💨 <b>Ощущается как:</b> {weather_data['feels_like']}°C
☁️ <b>Погода:</b> {weather_data['description']}

💧 <b>Влажность:</b> {weather_data['humidity']}%
📊 <b>Давление:</b> {weather_data['pressure']} мм рт.ст.
🌬️ <b>Ветер:</b> {weather_data['wind_speed']} м/с, {weather_data['wind_direction']}
☁️ <b>Облачность:</b> {weather_data['clouds']}%"""
        
        if weather_data.get('visibility'):
            message += f"\n👁️ <b>Видимость:</b> {weather_data['visibility']} км"
        
        message += f"""
🌅 <b>Восход:</b> {weather_data['sunrise']}
🌇 <b>Закат:</b> {weather_data['sunset']}"""
        
        return message

    def format_forecast_message(self, forecast_data: list[dict], city: str) -> str:
        """Форматирует прогноз погоды в читаемое сообщение"""
        message = f"📅 <b>Прогноз погоды в {city}</b>\n\n"
        
        for day in forecast_data:
            message += f"""{day['emoji']} <b>{day['day_name']}, {day['date']}</b>
🌡️ {day['temperature']}°C (ощущается {day['feels_like']}°C)
☁️ {day['description']}
💧 Влажность: {day['humidity']}%
🌬️ Ветер: {day['wind_speed']} м/с, {day['wind_direction']}
☁️ Облачность: {day['clouds']}%

"""
        
        return message.strip()

