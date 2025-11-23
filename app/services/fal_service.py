from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Optional

import fal_client
import httpx
from loguru import logger

from ..config import settings


class FalService:
    BASE_URL = "https://queue.fal.run"
    MODEL_TEXT_TO_IMAGE = "/fal-ai/nano-banana"
    MODEL_IMAGE_TO_IMAGE = "/fal-ai/nano-banana/edit"
    MODEL_GPT_IMAGE_EDIT = "/fal-ai/gpt-image-1/edit-image"
    MODEL_GPT_IMAGE_TEXT = "/fal-ai/gpt-image-1/text-to-image"

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key or settings.fal_key
        if not self._api_key:
            raise RuntimeError("Fal.ai API key не задан (env FAL_KEY или settings.fal_key).")
        os.environ.setdefault("FAL_KEY", self._api_key)
        self._client = httpx.AsyncClient(timeout=60)

    async def close(self) -> None:
        await self._client.aclose()

    async def upload_file(self, file_path: str | Path) -> str:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Файл для загрузки не найден: {path}")

        try:
            return await asyncio.to_thread(
                fal_client.upload_file,
                str(path),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fal.ai upload failed: {}", exc)
            raise RuntimeError("Не удалось загрузить изображение в Fal.ai") from exc

    async def generate_image(
        self,
        prompt: str,
        aspect_ratio: str = "1:1",
        output_format: str = "png",
        style: Optional[str] = None,
        image_urls: Optional[list[str]] = None,
        model: str = "nano-banana",
    ) -> str:
        if style:
            full_prompt = f"{prompt}\nСтиль: {style}"
        else:
            full_prompt = prompt

        if model == "gpt-image-1":
            if not image_urls:
                raise ValueError("gpt-image-1 требует хотя бы одно изображение для редактирования.")
            size_map = {
                "21:9": "1536x1024",
                "16:9": "1536x1024",
                "3:2": "1536x1024",
                "4:3": "1024x1024",
                "5:4": "1024x1024",
                "1:1": "1024x1024",
                "4:5": "1024x1536",
                "3:4": "1024x1536",
                "2:3": "1024x1536",
                "9:16": "1024x1536",
            }
            image_size = size_map.get(aspect_ratio, "auto")
            payload = {
                "prompt": full_prompt,
                "image_urls": image_urls,
                "image_size": image_size,
                "output_format": output_format,
                "num_images": 1,
            }
            target_path = self.MODEL_GPT_IMAGE_EDIT
        elif model == "gpt-image-1-text":
            size_map = {
                "21:9": "1536x1024",
                "16:9": "1536x1024",
                "3:2": "1536x1024",
                "4:3": "1024x1024",
                "5:4": "1024x1024",
                "1:1": "1024x1024",
                "4:5": "1024x1536",
                "3:4": "1024x1536",
                "2:3": "1024x1536",
                "9:16": "1024x1536",
            }
            image_size = size_map.get(aspect_ratio, "auto")
            payload = {
                "prompt": full_prompt,
                "image_size": image_size,
                "output_format": output_format,
                "num_images": 1,
            }
            target_path = self.MODEL_GPT_IMAGE_TEXT
        else:
            payload = {
                "prompt": full_prompt,
                "aspect_ratio": aspect_ratio,
                "output_format": output_format,
                "num_images": 1,
            }
            target_path = self.MODEL_TEXT_TO_IMAGE

            if image_urls:
                payload.update(
                    {
                        "image_urls": image_urls,
                    }
                )
                target_path = self.MODEL_IMAGE_TO_IMAGE

        headers = {
            "Authorization": f"Key {self._api_key}",
            "Content-Type": "application/json",
        }

        queue_url = f"{self.BASE_URL}{target_path}"
        logger.debug("Fal.ai request {} payload: {}", target_path, payload)
        response = await self._client.post(queue_url, json=payload, headers=headers)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "Fal.ai queue error {} for {}: {}",
                exc.response.status_code,
                target_path,
                exc.response.text,
            )
            if image_urls and exc.response.status_code == 404 and target_path == self.MODEL_IMAGE_TO_IMAGE:
                # Fallback: some deployments expose image-to-image on the base path.
                target_path = self.MODEL_TEXT_TO_IMAGE
                queue_url = f"{self.BASE_URL}{target_path}"
                response = await self._client.post(queue_url, json=payload, headers=headers)
                response.raise_for_status()
            else:
                raise
        data = response.json()
        logger.debug("Fal.ai queue response: {}", data)
        status_url = data.get("status_url") or data.get("statusUrl")
        result_url = data.get("response_url") or data.get("responseUrl")

        if not status_url or not result_url:
            logger.error("Fal.ai queue response missing URLs: {}", data)
            raise RuntimeError("Fal.ai ответ не содержит ссылку на статус/результат")

        for attempt in range(60):
            status_resp = await self._client.get(status_url, headers=headers)
            status_resp.raise_for_status()
            status_data = status_resp.json()
            status = status_data.get("status")
            logger.debug("Fal.ai status {}: {}", attempt, status_data)
            if status == "COMPLETED":
                break
            if status == "FAILED":
                raise RuntimeError(status_data.get("error", "Fal.ai returned failure"))
            await asyncio.sleep(2)
        else:
            raise TimeoutError("Fal.ai generation timed out")

        result_resp = await self._client.get(result_url, headers=headers)
        try:
            result_resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "Fal.ai result error {}: {}",
                exc.response.status_code,
                exc.response.text,
            )
            raise
        result_data = result_resp.json()
        logger.debug("Fal.ai result: {}", result_data)
        images = result_data.get("images") or []
        if not images:
            logger.error("Fal.ai completed but returned no images: {}", result_data)
            raise RuntimeError("Fal.ai did not return images")

        first_image = images[0]
        url = first_image.get("url")
        if not url:
            raise RuntimeError("Fal.ai image entry missing URL")
        return url

