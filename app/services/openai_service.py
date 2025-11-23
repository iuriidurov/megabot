from __future__ import annotations

from typing import Iterable, List, Mapping

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from ..config import settings


class OpenAIService:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def chat_completion(
        self,
        messages: Iterable[Mapping[str, str]],
        model: str = "gpt-4o-mini",
    ) -> str:
        message_payload: List[ChatCompletionMessageParam] = [
            {"role": msg["role"], "content": msg["content"]} for msg in messages
        ]

        response = await self._client.chat.completions.create(model=model, messages=message_payload)
        return response.choices[0].message.content or ""

    async def transcribe_audio(self, file_path: str, model: str = "whisper-1") -> str:
        with open(file_path, "rb") as audio_file:
            transcription = await self._client.audio.transcriptions.create(model=model, file=audio_file)
        return transcription.text or ""

    async def web_search(
        self,
        query: str,
        model: str = "gpt-4o",  # Используем gpt-4o с web_search tool (gpt-5 может быть недоступна)
        max_results: int = 5,
    ) -> str:
        """
        Выполняет веб-поиск через OpenAI Responses API с инструментом web_search.
        Собирает актуальную информацию из интернета по запросу.
        
        Args:
            query: Поисковый запрос
            model: Модель для использования (по умолчанию gpt-4o:online, которая поддерживает web_search)
                   Можно использовать gpt-5, если доступна
            max_results: Максимальное количество результатов поиска (не используется напрямую, но может быть полезно для логирования)
            
        Returns:
            Собранная информация из интернета с цитатами источников
        """
        try:
            # Используем Responses API с явным указанием web_search tool
            # Убираем :online суффикс, если он есть (для Responses API используется другой формат)
            model_name = model.replace(":online", "")
            
            response = await self._client.responses.create(
                model=model_name,
                input=query,
                tools=[{"type": "web_search"}],
            )
            
            # Извлекаем текст ответа
            # Responses API может возвращать output_text напрямую или через output items
            output_text = ""
            citations = []
            
            # Проверяем, есть ли output_text напрямую
            if hasattr(response, 'output_text') and response.output_text:
                output_text = response.output_text
            # Или проверяем output items
            elif hasattr(response, 'output') and response.output:
                for item in response.output:
                    if hasattr(item, 'content') and item.content:
                        for content_part in item.content:
                            if hasattr(content_part, 'text') and content_part.text:
                                output_text += content_part.text + "\n\n"
                            
                            # Извлекаем аннотации (цитаты) из content
                            if hasattr(content_part, 'annotations') and content_part.annotations:
                                for annotation in content_part.annotations:
                                    if hasattr(annotation, 'type') and annotation.type == 'url_citation':
                                        url = getattr(annotation, 'url', '') or (annotation.url_citation.url if hasattr(annotation, 'url_citation') else '')
                                        title = getattr(annotation, 'title', '') or (annotation.url_citation.title if hasattr(annotation, 'url_citation') and hasattr(annotation.url_citation, 'title') else '')
                                        if url:
                                            citations.append(f"- {title}: {url}" if title else f"- {url}")
            
            # Если все еще нет текста, пробуем получить через другие атрибуты
            if not output_text:
                # Пробуем получить через другие возможные пути
                if hasattr(response, 'text'):
                    output_text = response.text
                elif hasattr(response, 'content'):
                    output_text = str(response.content)
                else:
                    output_text = str(response)
            
            # Добавляем источники, если они есть
            if citations:
                output_text += "\n\n📚 Источники:\n" + "\n".join(citations)
            
            if not output_text.strip():
                raise RuntimeError("OpenAI веб-поиск не вернул результатов")
            
            return output_text.strip()
            
        except Exception as exc:
            # Если Responses API недоступен или произошла ошибка, возвращаем сообщение об ошибке
            raise RuntimeError(f"Не удалось выполнить веб-поиск через OpenAI: {exc}") from exc

