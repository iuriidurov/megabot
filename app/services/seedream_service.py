from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import httpx
from loguru import logger

from ..config import settings


class SeedreamTimeoutError(TimeoutError):
    def __init__(self, task_id: str) -> None:
        super().__init__("Seedream image generation timed out")
        self.task_id = task_id


class SeedreamService:
    """Сервис для работы с Seedream V4 через Kie.ai API (text-to-image и edit)"""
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
        self._client = httpx.AsyncClient(timeout=120, headers=headers)
        logger.info("SeedreamService инициализирован с Kie.ai API")

    async def close(self) -> None:
        await self._client.aclose()

    async def create_text_to_image_task(
        self,
        prompt: str,
        image_size: str = "square_hd",
        image_resolution: str = "1K",
        max_images: int = 1,
        seed: Optional[int] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": "bytedance/seedream-v4-text-to-image",
            "input": {
                "prompt": prompt,
                "image_size": image_size,
                "image_resolution": image_resolution,
                "max_images": max(1, min(int(max_images), 6)),
            },
        }
        if seed is not None:
            payload["input"]["seed"] = seed
        logger.info("Создание задачи Seedream Text-to-Image")
        logger.debug(f"Payload: {payload}")
        return await self._create_task(payload)

    async def create_edit_task(
        self,
        prompt: str,
        image_urls: List[str],
        image_size: str = "square_hd",
        image_resolution: str = "1K",
        max_images: int = 1,
        seed: Optional[int] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": "bytedance/seedream-v4-edit",
            "input": {
                "prompt": prompt,
                "image_urls": image_urls[:10],
                "image_size": image_size,
                "image_resolution": image_resolution,
                "max_images": max(1, min(int(max_images), 6)),
            },
        }
        if seed is not None:
            payload["input"]["seed"] = seed
        logger.info("Создание задачи Seedream Edit")
        logger.debug(f"Payload: {payload}")
        return await self._create_task(payload)

    async def _create_task(self, payload: Dict[str, Any]) -> str:
        try:
            response = await self._client.post(self.CREATE_TASK_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            logger.debug(f"Seedream createTask response: {data}")
            if data.get("code") != 200:
                raise RuntimeError(f"Seedream ошибка создания задачи: {data.get('msg')}")
            task_id = data.get("data", {}).get("taskId")
            if not task_id:
                raise RuntimeError("Seedream не вернул taskId")
            return task_id
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Seedream HTTP ошибка: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Seedream сетевая ошибка: {exc}") from exc

    async def get_status(self, task_id: str) -> Dict[str, Any]:
        try:
            response = await self._client.get(self.STATUS_URL, params={"taskId": task_id})
            response.raise_for_status()
            data = response.json()
            logger.debug(f"Seedream recordInfo response: {data}")
            return data
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Seedream HTTP ошибка статуса: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Seedream сетевая ошибка статуса: {exc}") from exc

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 90,
        check_interval: float = 2.0,
    ) -> List[str]:
        logger.info(f"Ожидание результата Seedream, taskId={task_id}")
        for attempt in range(max_attempts):
            await asyncio.sleep(check_interval)
            status = await self.get_status(task_id)
            if status.get("code") != 200:
                raise RuntimeError(status.get("msg", "Seedream ошибка статуса"))
            data = status.get("data") or status
            state = data.get("state")
            if state == "success":
                result_json = data.get("resultJson")
                try:
                    obj = json.loads(result_json) if isinstance(result_json, str) else result_json
                    urls = obj.get("resultUrls", [])
                    if not urls:
                        raise RuntimeError("Seedream success, но resultUrls пуст")
                    logger.info(f"Seedream успешно: {len(urls)} url")
                    return urls
                except Exception as e:
                    raise RuntimeError(f"Ошибка парсинга результата Seedream: {e}")
            if state == "fail":
                fail = data.get("failMsg") or "Неизвестная ошибка"
                raise RuntimeError(f"Seedream вернул fail: {fail}")
        raise SeedreamTimeoutError(task_id)


