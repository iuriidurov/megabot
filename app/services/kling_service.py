from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from ..config import settings


class KlingTimeoutError(TimeoutError):
    def __init__(self, task_id: str) -> None:
        super().__init__("Kling video generation timed out")
        self.task_id = task_id


class KlingService:
    """Сервис для работы с Kling v2.5 Turbo через Kie.ai API"""
    CREATE_TASK_URL = "https://api.kie.ai/api/v1/jobs/createTask"
    STATUS_URL = "https://api.kie.ai/api/v1/jobs/recordInfo"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.kie_api_key
        if not self._api_key:
            raise RuntimeError("Kie.ai API key (KIE_API_KEY) не задан.")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(timeout=300, headers=headers)
        logger.info("KlingService инициализирован с Kie.ai API")

    async def close(self) -> None:
        await self._client.aclose()

    async def create_text_to_video_task(
        self,
        prompt: str,
        duration: str = "5",
        aspect_ratio: str = "16:9",
        negative_prompt: str = "blur, distort, and low quality",
        cfg_scale: float = 0.5,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": "kling/v2-5-turbo-text-to-video-pro",
            "input": {
                "prompt": prompt,
                "duration": duration,
                "aspect_ratio": aspect_ratio,
                "negative_prompt": negative_prompt,
                "cfg_scale": cfg_scale,
            },
        }
        return await self._create_task(payload)

    async def create_image_to_video_task(
        self,
        prompt: str,
        image_url: str,
        duration: str = "5",
        negative_prompt: str = "blur, distort, and low quality",
        cfg_scale: float = 0.5,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": "kling/v2-5-turbo-image-to-video-pro",
            "input": {
                "prompt": prompt,
                "image_url": image_url,
                "duration": duration,
                "negative_prompt": negative_prompt,
                "cfg_scale": cfg_scale,
            },
        }
        return await self._create_task(payload)

    async def _create_task(self, payload: Dict[str, Any]) -> str:
        try:
            logger.info("Kling: создание задачи")
            logger.debug(f"Payload: {payload}")
            response = await self._client.post(self.CREATE_TASK_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            if data.get("code") != 200:
                raise RuntimeError(f"Kling ошибка создания задачи: {data.get('msg')}")
            task_id = data.get("data", {}).get("taskId")
            if not task_id:
                raise RuntimeError("Kling не вернул taskId")
            return task_id
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Kling HTTP ошибка: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Kling сетевая ошибка: {exc}") from exc

    async def get_status(self, task_id: str) -> Dict[str, Any]:
        try:
            response = await self._client.get(self.STATUS_URL, params={"taskId": task_id})
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Kling HTTP ошибка статуса: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Kling сетевая ошибка статуса: {exc}") from exc

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 180,
        check_interval: float = 5.0,
    ) -> str:
        logger.info(f"Ожидание результата Kling, taskId={task_id}")
        for _ in range(max_attempts):
            await asyncio.sleep(check_interval)
            status = await self.get_status(task_id)
            if status.get("code") != 200:
                raise RuntimeError(status.get("msg", "Kling ошибка статуса"))
            data = status.get("data") or status
            state = data.get("state")
            if state == "success":
                result_json = data.get("resultJson")
                try:
                    obj = json.loads(result_json) if isinstance(result_json, str) else result_json
                    urls = obj.get("resultUrls", [])
                    if not urls:
                        raise RuntimeError("Kling success, но resultUrls пуст")
                    return urls[0]
                except Exception as e:
                    raise RuntimeError(f"Ошибка парсинга результата Kling: {e}")
            if state == "fail":
                fail = data.get("failMsg") or "Неизвестная ошибка"
                raise RuntimeError(f"Kling вернул fail: {fail}")
        raise KlingTimeoutError(task_id)


