from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


IMAGE_KEYWORDS = (
    "нарисуй",
    "сгенерируй картинку",
    "сгенерируй изображение",
    "иллюстрацию",
    "picture",
    "image",
    "art",
    "photo",
    "картинку",
    "изображение",
)

ASPECT_RATIO_MAP = {
    "9:16": "9:16",
    "16:9": "16:9",
    "1:1": "1:1",
    "3:4": "3:4",
    "4:3": "4:3",
}


@dataclass
class ImageRequest:
    prompt: str
    aspect_ratio: str = "1:1"
    style: Optional[str] = None
    output_format: str = "png"
    image_urls: Optional[list[str]] = None


def detect_image_request(text: str, force: bool = False) -> Optional[ImageRequest]:
    lowered = text.lower()
    if not force and not any(keyword in lowered for keyword in IMAGE_KEYWORDS):
        return None

    style_match = re.search(r"(стиль|style)\s*[:\-]\s*([^\n,;]+)", text, flags=re.IGNORECASE)
    style = style_match.group(2).strip() if style_match else None

    format_match = re.search(r"(формат|format)\s*[:\-]\s*(png|jpeg|jpg|webp)", text, flags=re.IGNORECASE)
    fmt = (format_match.group(2).lower() if format_match else "png").replace("jpg", "jpeg")

    ratio = "1:1"
    for candidate, normalized in ASPECT_RATIO_MAP.items():
        if candidate in lowered:
            ratio = normalized
            break
    else:
        ratio_match = re.search(r"(\d\s*:\s*\d)", text)
        if ratio_match:
            ratio_candidate = ratio_match.group(1).replace(" ", "")
            ratio = ASPECT_RATIO_MAP.get(ratio_candidate, ratio)

    return ImageRequest(prompt=text.strip(), aspect_ratio=ratio, style=style, output_format=fmt)

