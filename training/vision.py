from __future__ import annotations

import base64
import binascii
from io import BytesIO
from typing import Any, Dict

from PIL import Image, UnidentifiedImageError
import torch


DEFAULT_VISION_WIDTH = 160
DEFAULT_VISION_HEIGHT = 96
DEFAULT_VISION_MEMORY_FRAMES = 2
MAX_VISION_PAYLOAD_BYTES = 2 * 1024 * 1024
MAX_SOURCE_PIXELS = 4096 * 4096


class VisionObservationError(ValueError):
    pass


def vision_pixel_count(width: int, height: int, memory_frames: int = 1) -> int:
    return max(int(width), 1) * max(int(height), 1) * 3 * max(int(memory_frames), 1)


def _decode_data_url(data_url: str) -> bytes:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise VisionObservationError("Vision observation must contain an image data URL")
    try:
        header, encoded = data_url.split(",", 1)
    except ValueError as error:
        raise VisionObservationError("Vision observation data URL is malformed") from error
    if ";base64" not in header.lower():
        raise VisionObservationError("Vision observation must use base64 encoding")
    if len(encoded) > (MAX_VISION_PAYLOAD_BYTES * 4 // 3) + 16:
        raise VisionObservationError("Vision observation exceeds the payload limit")
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise VisionObservationError("Vision observation contains invalid base64 data") from error
    if not payload or len(payload) > MAX_VISION_PAYLOAD_BYTES:
        raise VisionObservationError("Vision observation has an invalid payload size")
    return payload


def decode_vision_observation(
    observation: Dict[str, Any] | None,
    *,
    width: int = DEFAULT_VISION_WIDTH,
    height: int = DEFAULT_VISION_HEIGHT,
) -> torch.Tensor:
    """Decode one real browser frame into interleaved RGB values in [0, 1]."""

    if not isinstance(observation, dict):
        raise VisionObservationError("Vision training requires a rendered browser frame on every step")
    target_width = max(int(width), 1)
    target_height = max(int(height), 1)
    payload = _decode_data_url(observation.get("dataUrl"))
    try:
        with Image.open(BytesIO(payload)) as source:
            source.load()
            if source.width * source.height > MAX_SOURCE_PIXELS:
                raise VisionObservationError("Vision observation source image is too large")
            image = source.convert("RGB")
    except VisionObservationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise VisionObservationError("Vision observation is not a readable image") from error

    try:
        if image.size != (target_width, target_height):
            image = image.resize((target_width, target_height), Image.Resampling.BILINEAR)
        pixels = image.tobytes()
    finally:
        image.close()
    expected = vision_pixel_count(target_width, target_height)
    if len(pixels) != expected:
        raise VisionObservationError(f"Decoded vision frame has {len(pixels)} channels; expected {expected}")
    return torch.frombuffer(bytearray(pixels), dtype=torch.uint8).to(torch.float32).div_(255.0)
