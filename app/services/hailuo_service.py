from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from ..config import settings


class HailuoTimeoutError(TimeoutError):
    def __init__(self, task_id: str) -> None:
        super().__init__("Hailuo 2.3 image-to-video timed out")
        self.task_id = task_id


class HailuoService:
    """Сервис для работы с Hailuo 2.3 (image-to-video standard/pro) через Kie.ai API"""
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
        logger.info("HailuoService инициализирован с Kie.ai API")

    async def close(self) -> None:
        await self._client.aclose()

    async def create_image_to_video_task(
        self,
        prompt: str,
        image_url: str,
        duration: str = "6",
        resolution: str = "768P",
        model: str = "hailuo/2-3-image-to-video-standard",
    ) -> str:
        payload: Dict[str, Any] = {
            "model": model,
            "input": {
                "prompt": prompt,
                "image_url": image_url,
                "duration": duration,
                "resolution": resolution,
            },
        }
        return await self._create_task(payload)

    async def _create_task(self, payload: Dict[str, Any]) -> str:
        try:
            logger.info("Hailuo: создание задачи")
            logger.debug(f"Payload: {payload}")
            response = await self._client.post(self.CREATE_TASK_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            if data.get("code") != 200:
                raise RuntimeError(f"Hailuo ошибка создания задачи: {data.get('msg')}")
            task_id = data.get("data", {}).get("taskId")
            if not task_id:
                raise RuntimeError("Hailuo не вернул taskId")
            return task_id
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Hailuo HTTP ошибка: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Hailuo сетевая ошибка: {exc}") from exc

    async def get_status(self, task_id: str) -> Dict[str, Any]:
        try:
            response = await self._client.get(self.STATUS_URL, params={"taskId": task_id})
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Hailuo HTTP ошибка статуса: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Hailuo сетевая ошибка статуса: {exc}") from exc

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 180,
        check_interval: float = 5.0,
    ) -> str:
        logger.info(f"Ожидание результата Hailuo, taskId={task_id}")
        for _ in range(max_attempts):
            await asyncio.sleep(check_interval)
            status = await self.get_status(task_id)
            if status.get("code") != 200:
                raise RuntimeError(status.get("msg", "Hailuo ошибка статуса"))
            data = status.get("data") or status
            state = data.get("state")
            if state == "success":
                result_json = data.get("resultJson")
                try:
                    obj = json.loads(result_json) if isinstance(result_json, str) else result_json
                    urls = obj.get("resultUrls", [])
                    if not urls:
                        raise RuntimeError("Hailuo success, но resultUrls пуст")
                    return urls[0]
                except Exception as e:
                    raise RuntimeError(f"Ошибка парсинга результата Hailuo: {e}")
            if state == "fail":
                fail = data.get("failMsg") or "Неизвестная ошибка"
                raise RuntimeError(f"Hailuo вернул fail: {fail}")
        raise HailuoTimeoutError(task_id)


