from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import httpx
from loguru import logger

from ..config import settings


class IdeogramTimeoutError(TimeoutError):
    def __init__(self, task_id: str) -> None:
        super().__init__("Ideogram image generation timed out")
        self.task_id = task_id


class IdeogramService:
    """Сервис для работы с Ideogram V3 через Kie.ai API"""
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
        logger.info("IdeogramService инициализирован с Kie.ai API")

    async def close(self) -> None:
        await self._client.aclose()

    async def create_text_to_image_task(
        self,
        prompt: str,
        style: str = "AUTO",
        image_size: str = "square_hd",
        num_images: str = "1",
        negative_prompt: Optional[str] = None,
        rendering_speed: str = "BALANCED",
        expand_prompt: bool = True,
        seed: Optional[int] = None,
    ) -> str:
        """Создать задачу text-to-image"""
        payload: Dict[str, Any] = {
            "model": "ideogram/v3-text-to-image",
            "input": {
                "prompt": prompt,
                "style": style,
                "image_size": image_size,
                "num_images": num_images,
                "rendering_speed": rendering_speed,
                "expand_prompt": expand_prompt,
            },
        }
        if negative_prompt:
            payload["input"]["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["input"]["seed"] = seed
        logger.info("Создание задачи Ideogram Text-to-Image")
        logger.debug(f"Payload: {payload}")
        return await self._create_task(payload)

    async def create_remix_task(
        self,
        prompt: str,
        image_url: str,
        rendering_speed: str = "BALANCED",
        expand_prompt: bool = True,
        num_images: str = "1",
        strength: float = 0.5,
        style: Optional[str] = None,
        image_size: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> str:
        """Создать задачу remix (редактирование)"""
        payload: Dict[str, Any] = {
            "model": "ideogram/v3-remix",
            "input": {
                "prompt": prompt,
                "image_url": image_url,
                "rendering_speed": rendering_speed,
                "expand_prompt": expand_prompt,
                "num_images": num_images,
                "strength": strength,  # Сила влияния исходного изображения (0.01-1.0, меньше = больше изменений)
            },
        }
        if style:
            payload["input"]["style"] = style
        if image_size:
            payload["input"]["image_size"] = image_size
        if negative_prompt:
            payload["input"]["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["input"]["seed"] = seed
        logger.info("Создание задачи Ideogram Remix")
        logger.info(f"Prompt: {prompt[:100]}...")
        logger.info(f"Image URL: {image_url[:100]}...")
        logger.info(f"Strength: {strength}")
        logger.debug(f"Full Payload: {payload}")
        return await self._create_task(payload)

    async def create_character_task(
        self,
        prompt: str,
        reference_image_urls: List[str],
        style: str = "AUTO",
        image_size: str = "square_hd",
        num_images: str = "1",
        negative_prompt: Optional[str] = None,
        rendering_speed: str = "BALANCED",
        expand_prompt: bool = True,
        seed: Optional[int] = None,
    ) -> str:
        """Создать задачу создания AI-персонажа"""
        payload: Dict[str, Any] = {
            "model": "ideogram/character",
            "input": {
                "prompt": prompt,
                "reference_image_urls": reference_image_urls[:1],  # Только первое изображение поддерживается
                "style": style,
                "image_size": image_size,
                "num_images": num_images,
                "rendering_speed": rendering_speed,
                "expand_prompt": expand_prompt,
            },
        }
        if negative_prompt:
            payload["input"]["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["input"]["seed"] = seed
        logger.info("Создание задачи Ideogram Character")
        logger.debug(f"Payload: {payload}")
        return await self._create_task(payload)

    async def create_character_edit_task(
        self,
        prompt: str,
        image_url: str,
        mask_url: str,
        reference_image_urls: List[str],
        rendering_speed: str = "BALANCED",
        style: str = "AUTO",
        expand_prompt: bool = True,
        num_images: str = "1",
        seed: Optional[int] = None,
    ) -> str:
        """Создать задачу редактирования AI-персонажа"""
        payload: Dict[str, Any] = {
            "model": "ideogram/character-edit",
            "input": {
                "prompt": prompt,
                "image_url": image_url,
                "mask_url": mask_url,
                "reference_image_urls": reference_image_urls[:1],  # Только первое изображение поддерживается
                "rendering_speed": rendering_speed,
                "style": style,
                "expand_prompt": expand_prompt,
                "num_images": num_images,
            },
        }
        if seed is not None:
            payload["input"]["seed"] = seed
        logger.info("Создание задачи Ideogram Character Edit")
        logger.debug(f"Payload: {payload}")
        return await self._create_task(payload)

    async def create_character_remix_task(
        self,
        prompt: str,
        image_url: str,
        reference_image_urls: List[str],
        rendering_speed: str = "BALANCED",
        style: str = "AUTO",
        expand_prompt: bool = True,
        image_size: str = "square_hd",
        num_images: str = "1",
        strength: float = 0.8,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> str:
        """Создать задачу ремикса AI-персонажа"""
        payload: Dict[str, Any] = {
            "model": "ideogram/character-remix",
            "input": {
                "prompt": prompt,
                "image_url": image_url,
                "reference_image_urls": reference_image_urls[:1],  # Только первое изображение поддерживается
                "rendering_speed": rendering_speed,
                "style": style,
                "expand_prompt": expand_prompt,
                "image_size": image_size,
                "num_images": num_images,
                "strength": strength,
            },
        }
        if negative_prompt:
            payload["input"]["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["input"]["seed"] = seed
        logger.info("Создание задачи Ideogram Character Remix")
        logger.debug(f"Payload: {payload}")
        return await self._create_task(payload)

    async def _create_task(self, payload: Dict[str, Any]) -> str:
        try:
            response = await self._client.post(self.CREATE_TASK_URL, json=payload)
            response.raise_for_status()
            data = response.json()
            logger.debug(f"Ideogram createTask response: {data}")
            if data.get("code") != 200:
                raise RuntimeError(f"Ideogram ошибка создания задачи: {data.get('msg')}")
            task_id = data.get("data", {}).get("taskId")
            if not task_id:
                raise RuntimeError("Ideogram не вернул taskId")
            return task_id
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Ideogram HTTP ошибка: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Ideogram сетевая ошибка: {exc}") from exc

    async def get_status(self, task_id: str) -> Dict[str, Any]:
        try:
            response = await self._client.get(self.STATUS_URL, params={"taskId": task_id})
            response.raise_for_status()
            data = response.json()
            logger.debug(f"Ideogram recordInfo response: {data}")
            return data
        except httpx.HTTPStatusError as exc:
            text = exc.response.text if exc.response else "Нет ответа"
            raise RuntimeError(f"Ideogram HTTP ошибка статуса: {text}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Ideogram сетевая ошибка статуса: {exc}") from exc

    async def wait_for_result(
        self,
        task_id: str,
        max_attempts: int = 90,
        check_interval: float = 2.0,
    ) -> List[str]:
        logger.info(f"Ожидание результата Ideogram, taskId={task_id}")
        for attempt in range(max_attempts):
            await asyncio.sleep(check_interval)
            status = await self.get_status(task_id)
            if status.get("code") != 200:
                raise RuntimeError(status.get("msg", "Ideogram ошибка статуса"))
            data = status.get("data") or status
            state = data.get("state")
            if state == "success":
                result_json = data.get("resultJson")
                try:
                    obj = json.loads(result_json) if isinstance(result_json, str) else result_json
                    urls = obj.get("resultUrls", [])
                    if not urls:
                        raise RuntimeError("Ideogram success, но resultUrls пуст")
                    logger.info(f"Ideogram успешно: {len(urls)} url")
                    return urls
                except Exception as e:
                    raise RuntimeError(f"Ошибка парсинга результата Ideogram: {e}")
            if state == "fail":
                fail = data.get("failMsg") or "Неизвестная ошибка"
                raise RuntimeError(f"Ideogram вернул fail: {fail}")
        raise IdeogramTimeoutError(task_id)

