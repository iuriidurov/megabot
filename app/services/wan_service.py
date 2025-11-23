from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from ..config import settings


class WanTimeoutError(TimeoutError):
    def __init__(self, task_id: str) -> None:
        super().__init__("WAN 2.5 video generation timed out")
        self.task_id = task_id


class WanService:
    """Сервис для работы с WAN 2.5 через Kie.ai API"""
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
        logger.info("WanService инициализирован с Kie.ai API")

    async def close(self) -> None:
        await self._client.aclose()

    async def create_text_to_video_task(
        self,
        prompt: str,
        duration: str = "5",
        aspect_ratio: str = "16:9",
        resolution: str = "1080p",
        negative_prompt: str = "",
        enable_prompt_expansion: bool = True,
        seed: Optional[int] = None,
    ) -> str:
        input_obj: Dict[str, Any] = {
            "prompt": prompt,
            "duration": duration,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "negative_prompt": negative_prompt,
            "enable_prompt_expansion": enable_prompt_expansion,
        }
        if seed is not None:
            input_obj["seed"] = seed
        payload: Dict[str, Any] = {
            "model": "wan/2-5-text-to-video",
            "input": input_obj,
        }
        return await self._create_task(payload)

    async def create_image_to_video_task(
        self,
        prompt: str,
        image_url: str,
        duration: str = "5",
        resolution: str = "1080p",
        negative_prompt: str = "",
        enable_prompt_expansion: bool = True,
        seed: Optional[int] = None,
    ) -> str:
        input_obj: Dict[str, Any] = {
            "prompt": prompt,
            "image_url": image_url,
            "duration": duration,
            "resolution": resolution,
            "negative_prompt": negative_prompt,
            "enable_prompt_expansion": enable_prompt_expansion,
        }
        if seed is not None:
            input_obj["seed"] = seed
        payload: Dict[str, Any] = {
            "model": "wan/2-5-image-to-video",
            "input": input_obj,
        }
        return await self._create_task(payload)

    async def _create_task(self, payload: Dict[str, Any]) -> str:
        try:
            logger.info("WAN 2.5: создание задачи")
            logger.debug(f"Payload: {payload}")
            response = await self._client.post(self.CREATE_TASK_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            if data.get("code") != 200:
                raise RuntimeError(f"WAN ошибка создания задачи: {data.get('msg')}")
            task_id = data.get("data", {}).get("taskId")
            if not task_id:
                raise RuntimeError("WAN не вернул taskId")
            return task_id
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"WAN HTTP ошибка: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"WAN сетевая ошибка: {exc}") from exc

    async def get_status(self, task_id: str) -> Dict[str, Any]:
        try:
            response = await self._client.get(self.STATUS_URL, params={"taskId": task_id})
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"WAN HTTP ошибка статуса: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"WAN сетевая ошибка статуса: {exc}") from exc

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 180,
        check_interval: float = 5.0,
    ) -> str:
        logger.info(f"Ожидание результата WAN 2.5, taskId={task_id}")
        for _ in range(max_attempts):
            await asyncio.sleep(check_interval)
            status = await self.get_status(task_id)
            if status.get("code") != 200:
                raise RuntimeError(status.get("msg", "WAN ошибка статуса"))
            data = status.get("data") or status
            state = data.get("state")
            if state == "success":
                result_json = data.get("resultJson")
                try:
                    obj = json.loads(result_json) if isinstance(result_json, str) else result_json
                    urls = obj.get("resultUrls", [])
                    if not urls:
                        raise RuntimeError("WAN success, но resultUrls пуст")
                    return urls[0]
                except Exception as e:
                    raise RuntimeError(f"Ошибка парсинга результата WAN: {e}")
            if state == "fail":
                fail = data.get("failMsg") or "Неизвестная ошибка"
                raise RuntimeError(f"WAN вернул fail: {fail}")
        raise WanTimeoutError(task_id)


