from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from ..config import settings


class SeedanceTimeoutError(TimeoutError):
    def __init__(self, task_id: str) -> None:
        super().__init__("Seedance video generation timed out")
        self.task_id = task_id


class SeedanceService:
    """Сервис для работы с Seedance V1 (Text-to-Video, Image-to-Video) через Kie.ai API"""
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
        logger.info("SeedanceService инициализирован с Kie.ai API")

    async def close(self) -> None:
        await self._client.aclose()

    async def create_text_to_video_task(
        self,
        model: str,
        prompt: str,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
        duration: str = "5",
        camera_fixed: bool = False,
        seed: Optional[int] = None,
        enable_safety_checker: bool = True,
    ) -> str:
        input_obj: Dict[str, Any] = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "duration": duration,
            "camera_fixed": camera_fixed,
            "enable_safety_checker": enable_safety_checker,
        }
        if seed is not None:
            input_obj["seed"] = seed
        payload = {"model": model, "input": input_obj}
        return await self._create_task(payload)

    async def create_image_to_video_task(
        self,
        model: str,
        prompt: str,
        image_url: str,
        resolution: str = "720p",
        duration: str = "5",
        camera_fixed: Optional[bool] = None,
        seed: Optional[int] = None,
        enable_safety_checker: Optional[bool] = None,
        end_image_url: Optional[str] = None,
    ) -> str:
        input_obj: Dict[str, Any] = {
            "prompt": prompt,
            "image_url": image_url,
            "resolution": resolution,
            "duration": duration,
        }
        # Опциональные поля для lite/pro отличаются, добавляем, если заданы
        if camera_fixed is not None:
            input_obj["camera_fixed"] = camera_fixed
        if seed is not None:
            input_obj["seed"] = seed
        if enable_safety_checker is not None:
            input_obj["enable_safety_checker"] = enable_safety_checker
        if end_image_url:
            input_obj["end_image_url"] = end_image_url
        payload = {"model": model, "input": input_obj}
        return await self._create_task(payload)

    async def _create_task(self, payload: Dict[str, Any]) -> str:
        try:
            logger.info("Seedance: создание задачи")
            logger.debug(f"Payload: {payload}")
            response = await self._client.post(self.CREATE_TASK_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            if data.get("code") != 200:
                raise RuntimeError(f"Seedance ошибка создания задачи: {data.get('msg')}")
            task_id = data.get("data", {}).get("taskId")
            if not task_id:
                raise RuntimeError("Seedance не вернул taskId")
            return task_id
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Seedance HTTP ошибка: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Seedance сетевая ошибка: {exc}") from exc

    async def get_status(self, task_id: str) -> Dict[str, Any]:
        try:
            response = await self._client.get(self.STATUS_URL, params={"taskId": task_id})
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Seedance HTTP ошибка статуса: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Seedance сетевая ошибка статуса: {exc}") from exc

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 180,
        check_interval: float = 5.0,
    ) -> str:
        for _ in range(max_attempts):
            await asyncio.sleep(check_interval)
            status = await self.get_status(task_id)
            if status.get("code") != 200:
                raise RuntimeError(status.get("msg", "Seedance ошибка статуса"))
            data = status.get("data") or status
            state = data.get("state")
            if state == "success":
                result_json = data.get("resultJson")
                try:
                    obj = json.loads(result_json) if isinstance(result_json, str) else result_json
                    urls = obj.get("resultUrls", [])
                    if not urls:
                        raise RuntimeError("Seedance success, но resultUrls пуст")
                    return urls[0]
                except Exception as e:
                    raise RuntimeError(f"Ошибка парсинга результата Seedance: {e}")
            if state == "fail":
                fail = data.get("failMsg") or "Неизвестная ошибка"
                raise RuntimeError(f"Seedance вернул fail: {fail}")
        raise SeedanceTimeoutError(task_id)


