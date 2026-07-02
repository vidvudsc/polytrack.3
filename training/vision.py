from __future__ import annotations

import base64
import binascii
from io import BytesIO
import math
from typing import Any, Dict, List


DEFAULT_VISION_FEATURE_WIDTH = 336
DEFAULT_VISION_FEATURE_HEIGHT = 196
DEFAULT_VISION_CHANNELS = 3


def _clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def _empty(width: int, height: int, channels: int = DEFAULT_VISION_CHANNELS) -> List[float]:
    return [0.0] * (max(width, 1) * max(height, 1) * max(channels, 1))


def _decode_data_url(data_url: Any) -> bytes | None:
    if not isinstance(data_url, str) or "," not in data_url:
        return None
    header, payload = data_url.split(",", 1)
    if "base64" not in header:
        return None
    try:
        return base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error):
        return None


def _decode_rgb_image(observation: Dict[str, Any] | None):
    if not isinstance(observation, dict):
        return None
    encoded = _decode_data_url(observation.get("dataUrl"))
    if encoded is None:
        return None
    try:
        from PIL import Image

        image = Image.open(BytesIO(encoded))
        return image.convert("RGB")
    except Exception:
        return None


def _rgb_image_data_url(image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _resample_nearest(values: List[float], source_width: int, source_height: int, width: int, height: int) -> List[float]:
    if source_width == width and source_height == height:
        return values[: width * height]
    output: List[float] = []
    for y in range(height):
        source_y = min(source_height - 1, int((y + 0.5) * source_height / height))
        row_offset = source_y * source_width
        for x in range(width):
            source_x = min(source_width - 1, int((x + 0.5) * source_width / width))
            output.append(values[row_offset + source_x])
    return output


def flatten_vision_observation(
    observation: Dict[str, Any] | None,
    *,
    width: int = DEFAULT_VISION_FEATURE_WIDTH,
    height: int = DEFAULT_VISION_FEATURE_HEIGHT,
) -> List[float]:
    width = max(int(width), 1)
    height = max(int(height), 1)
    if not isinstance(observation, dict):
        return _empty(width, height)

    if observation.get("kind") == "rgb_image":
        image = _decode_rgb_image(observation)
        if image is None:
            return _empty(width, height)
        try:
            from PIL import Image

            resized = image.resize((width, height), Image.Resampling.BILINEAR)
            values: List[float] = []
            for red, green, blue in resized.getdata():
                values.extend((red / 255.0, green / 255.0, blue / 255.0))
            return values
        finally:
            image.close()

    if observation.get("kind") != "pixels":
        return _empty(width, height)

    source_width = max(int(observation.get("width") or 0), 1)
    source_height = max(int(observation.get("height") or 0), 1)
    raw_values = observation.get("values")
    if not isinstance(raw_values, list):
        return _empty(width, height)

    expected = source_width * source_height
    if len(raw_values) < expected:
        return _empty(width, height)

    values = [_clamp01(value) for value in raw_values[:expected]]
    luma = _resample_nearest(values, source_width, source_height, width, height)
    rgb: List[float] = []
    for value in luma:
        rgb.extend((value, value, value))
    return rgb


class VisionObservationEncoder:
    def __init__(
        self,
        *,
        backend: str = "auto",
        model_name: str = "facebook/dinov2-small",
        device: str = "cpu",
        pool: str = "cls",
    ) -> None:
        if backend not in {"auto", "dino", "raw"}:
            raise ValueError(f"Unsupported vision backend: {backend}")
        if pool not in {"cls", "mean"}:
            raise ValueError(f"Unsupported vision pool: {pool}")
        self.backend = backend
        self.model_name = model_name
        self.device = device
        self.pool = pool
        self._processor = None
        self._model = None
        self._torch = None
        self._last_data_url: str | None = None
        self._last_features_key: str | None = None
        self._last_features: List[float] | None = None
        self.active_backend = "raw" if backend == "raw" else "dino"
        self.fallback_reason: str | None = None

    def encode(
        self,
        observation: Dict[str, Any] | None,
        *,
        width: int = DEFAULT_VISION_FEATURE_WIDTH,
        height: int = DEFAULT_VISION_FEATURE_HEIGHT,
        feature_mode: str = "summary",
        token_grid: tuple[int, int] = (6, 3),
    ) -> List[float]:
        if feature_mode not in {"summary", "tokens"}:
            raise ValueError(f"Unsupported vision feature mode: {feature_mode}")
        if self.backend == "raw" or (self.backend == "auto" and self.active_backend == "raw" and self.fallback_reason):
            self.active_backend = "raw"
            return flatten_vision_observation(observation, width=width, height=height)
        try:
            if feature_mode == "tokens":
                return self._encode_dino_tokens(observation, token_grid=token_grid)
            return self._encode_dino(observation)
        except Exception as error:
            if self.backend == "dino":
                raise RuntimeError(
                    "DINO vision backend failed. Install/update training requirements and verify the model can load."
                ) from error
            self.active_backend = "raw"
            self.fallback_reason = str(error)
            return flatten_vision_observation(observation, width=width, height=height)

    def encode_many(
        self,
        observations: List[Dict[str, Any] | None],
        *,
        width: int = DEFAULT_VISION_FEATURE_WIDTH,
        height: int = DEFAULT_VISION_FEATURE_HEIGHT,
        feature_mode: str = "summary",
        token_grid: tuple[int, int] = (6, 3),
    ) -> List[List[float]]:
        if feature_mode not in {"summary", "tokens"}:
            raise ValueError(f"Unsupported vision feature mode: {feature_mode}")
        if self.backend == "raw" or (self.backend == "auto" and self.active_backend == "raw" and self.fallback_reason):
            self.active_backend = "raw"
            return [flatten_vision_observation(observation, width=width, height=height) for observation in observations]
        try:
            if feature_mode == "tokens":
                return self._encode_dino_token_batch(observations, token_grid=token_grid)
            return self._encode_dino_batch(observations)
        except Exception as error:
            if self.backend == "dino":
                raise RuntimeError(
                    "DINO vision backend batch failed. Install/update training requirements and verify the model can load."
                ) from error
            self.active_backend = "raw"
            self.fallback_reason = str(error)
            return [flatten_vision_observation(observation, width=width, height=height) for observation in observations]

    def _load_dino(self) -> None:
        if self._model is not None and self._processor is not None and self._torch is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._torch = torch
        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)
        self.active_backend = "dino"

    def _processor_kwargs(self) -> Dict[str, Any]:
        return {
            "return_tensors": "pt",
            "do_resize": False,
            "do_center_crop": False,
        }

    def _encode_dino(self, observation: Dict[str, Any] | None) -> List[float]:
        data_url = observation.get("dataUrl") if isinstance(observation, dict) else None
        cache_key = f"summary:{self.pool}:{data_url}"
        if (
            isinstance(data_url, str)
            and data_url == self._last_data_url
            and cache_key == self._last_features_key
            and self._last_features is not None
        ):
            return self._last_features[:]
        image = _decode_rgb_image(observation)
        if image is None:
            raise ValueError("missing rgb_image observation")
        self._load_dino()
        assert self._processor is not None
        assert self._model is not None
        assert self._torch is not None
        torch = self._torch
        try:
            inputs = self._processor(images=image, **self._processor_kwargs())
        finally:
            image.close()
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            try:
                outputs = self._model(**inputs, interpolate_pos_encoding=True)
            except TypeError:
                outputs = self._model(**inputs)
            hidden = outputs.last_hidden_state.float()
            if self.pool == "mean":
                features = hidden[:, 1:, :].mean(dim=1)
            else:
                features = hidden[:, 0, :]
            features = torch.nn.functional.normalize(features, dim=-1)
        encoded = [float(value) for value in features.squeeze(0).cpu().tolist()]
        if isinstance(data_url, str):
            self._last_data_url = data_url
            self._last_features_key = cache_key
            self._last_features = encoded[:]
        return encoded

    def _pooled_patch_tokens(self, hidden, input_width: int, input_height: int, token_grid: tuple[int, int]):
        assert self._torch is not None
        torch = self._torch
        token_grid_x = max(int(token_grid[0]), 1)
        token_grid_y = max(int(token_grid[1]), 1)
        patch_count = max(int(hidden.shape[1]) - 1, 1)
        grid_height, grid_width = self._attention_grid(input_width, input_height, patch_count)
        patches = hidden[:, 1 : 1 + grid_height * grid_width, :].float()
        patches = patches.reshape(hidden.shape[0], grid_height, grid_width, hidden.shape[-1]).permute(0, 3, 1, 2)
        pooled = torch.nn.functional.adaptive_avg_pool2d(patches, (token_grid_y, token_grid_x))
        pooled = pooled.permute(0, 2, 3, 1).reshape(hidden.shape[0], token_grid_y * token_grid_x, hidden.shape[-1])
        return torch.nn.functional.normalize(pooled, dim=-1)

    def _encode_dino_tokens(
        self,
        observation: Dict[str, Any] | None,
        *,
        token_grid: tuple[int, int] = (6, 3),
    ) -> List[float]:
        data_url = observation.get("dataUrl") if isinstance(observation, dict) else None
        token_grid_x = max(int(token_grid[0]), 1)
        token_grid_y = max(int(token_grid[1]), 1)
        cache_key = f"tokens:{token_grid_x}x{token_grid_y}:{data_url}"
        if (
            isinstance(data_url, str)
            and data_url == self._last_data_url
            and cache_key == self._last_features_key
            and self._last_features is not None
        ):
            return self._last_features[:]
        image = _decode_rgb_image(observation)
        if image is None:
            raise ValueError("missing rgb_image observation")
        self._load_dino()
        assert self._processor is not None
        assert self._model is not None
        assert self._torch is not None
        torch = self._torch
        try:
            inputs = self._processor(images=image, **self._processor_kwargs())
        finally:
            image.close()
        pixel_values = inputs.get("pixel_values")
        input_height = int(pixel_values.shape[-2]) if pixel_values is not None else DEFAULT_VISION_FEATURE_HEIGHT
        input_width = int(pixel_values.shape[-1]) if pixel_values is not None else DEFAULT_VISION_FEATURE_WIDTH
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            try:
                outputs = self._model(**inputs, interpolate_pos_encoding=True)
            except TypeError:
                outputs = self._model(**inputs)
            tokens = self._pooled_patch_tokens(outputs.last_hidden_state.float(), input_width, input_height, (token_grid_x, token_grid_y))
        encoded = [float(value) for value in tokens.squeeze(0).reshape(-1).cpu().tolist()]
        if isinstance(data_url, str):
            self._last_data_url = data_url
            self._last_features_key = cache_key
            self._last_features = encoded[:]
        return encoded

    def _encode_dino_batch(self, observations: List[Dict[str, Any] | None]) -> List[List[float]]:
        if not observations:
            return []
        if len(observations) == 1:
            return [self._encode_dino(observations[0])]
        images = []
        try:
            for observation in observations:
                image = _decode_rgb_image(observation)
                if image is None:
                    raise ValueError("missing rgb_image observation")
                images.append(image)
            self._load_dino()
            assert self._processor is not None
            assert self._model is not None
            assert self._torch is not None
            torch = self._torch
            inputs = self._processor(images=images, **self._processor_kwargs())
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                try:
                    outputs = self._model(**inputs, interpolate_pos_encoding=True)
                except TypeError:
                    outputs = self._model(**inputs)
                hidden = outputs.last_hidden_state.float()
                if self.pool == "mean":
                    features = hidden[:, 1:, :].mean(dim=1)
                else:
                    features = hidden[:, 0, :]
                features = torch.nn.functional.normalize(features, dim=-1)
            return [[float(value) for value in row] for row in features.cpu().tolist()]
        finally:
            for image in images:
                image.close()

    def _encode_dino_token_batch(
        self,
        observations: List[Dict[str, Any] | None],
        *,
        token_grid: tuple[int, int] = (6, 3),
    ) -> List[List[float]]:
        if not observations:
            return []
        if len(observations) == 1:
            return [self._encode_dino_tokens(observations[0], token_grid=token_grid)]
        token_grid_x = max(int(token_grid[0]), 1)
        token_grid_y = max(int(token_grid[1]), 1)
        images = []
        try:
            for observation in observations:
                image = _decode_rgb_image(observation)
                if image is None:
                    raise ValueError("missing rgb_image observation")
                images.append(image)
            self._load_dino()
            assert self._processor is not None
            assert self._model is not None
            assert self._torch is not None
            torch = self._torch
            inputs = self._processor(images=images, **self._processor_kwargs())
            pixel_values = inputs.get("pixel_values")
            input_height = int(pixel_values.shape[-2]) if pixel_values is not None else DEFAULT_VISION_FEATURE_HEIGHT
            input_width = int(pixel_values.shape[-1]) if pixel_values is not None else DEFAULT_VISION_FEATURE_WIDTH
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                try:
                    outputs = self._model(**inputs, interpolate_pos_encoding=True)
                except TypeError:
                    outputs = self._model(**inputs)
                tokens = self._pooled_patch_tokens(outputs.last_hidden_state.float(), input_width, input_height, (token_grid_x, token_grid_y))
            return [[float(value) for value in row.reshape(-1).cpu().tolist()] for row in tokens]
        finally:
            for image in images:
                image.close()

    def dino_attention_overlay(self, observation: Dict[str, Any] | None) -> Dict[str, Any]:
        image = _decode_rgb_image(observation)
        if image is None:
            raise ValueError("missing rgb_image observation")
        try:
            self._load_dino()
            assert self._processor is not None
            assert self._model is not None
            assert self._torch is not None
            torch = self._torch
            inputs = self._processor(images=image, **self._processor_kwargs())
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            pixel_values = inputs.get("pixel_values")
            input_height = int(pixel_values.shape[-2]) if pixel_values is not None else image.height
            input_width = int(pixel_values.shape[-1]) if pixel_values is not None else image.width
            with torch.inference_mode():
                attentions = None
                try:
                    outputs = self._model(**inputs, interpolate_pos_encoding=True, output_attentions=True)
                except TypeError:
                    outputs = self._model(**inputs, output_attentions=True)
                except Exception:
                    try:
                        outputs = self._model(**inputs, interpolate_pos_encoding=True)
                    except TypeError:
                        outputs = self._model(**inputs)
                hidden = outputs.last_hidden_state.float()
                attentions = getattr(outputs, "attentions", attentions)
                patch_count = max(int(hidden.shape[1]) - 1, 1)
                if attentions and attentions[-1] is not None:
                    attention = attentions[-1][0, :, 0, 1:].float().mean(dim=0)
                    visualization_kind = "cls_attention"
                else:
                    cls_feature = torch.nn.functional.normalize(hidden[0, 0:1, :].float(), dim=-1)
                    patches = torch.nn.functional.normalize(hidden[0, 1:, :].float(), dim=-1)
                    attention = (patches * cls_feature).sum(dim=-1)
                    visualization_kind = "cls_patch_similarity"
                if int(attention.numel()) != patch_count:
                    attention = attention[:patch_count]
                grid_height, grid_width = self._attention_grid(input_width, input_height, int(attention.numel()))
                attention = attention[: grid_height * grid_width].reshape(1, 1, grid_height, grid_width)
                low = torch.quantile(attention.flatten(), 0.10)
                high = torch.quantile(attention.flatten(), 0.95).clamp_min(low + 1e-6)
                attention = ((attention - low) / (high - low)).clamp(0.0, 1.0).pow(1.35)
                attention = torch.nn.functional.interpolate(
                    attention,
                    size=(image.height, image.width),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze()
                heat = attention.clamp(0.0, 1.0).cpu()

            from PIL import Image

            base = image.convert("RGBA")
            pixels = []
            heat_values = heat.reshape(-1).tolist()
            for value in heat_values:
                red = 255
                green = int(42 + 190 * value)
                blue = int(28 * (1.0 - value))
                alpha = int(12 + 190 * value)
                pixels.append((red, green, blue, alpha))
            overlay = Image.new("RGBA", image.size)
            overlay.putdata(pixels)
            composed = Image.alpha_composite(base, overlay)
            return {
                "kind": visualization_kind,
                "dataUrl": _rgb_image_data_url(composed.convert("RGB")),
                "width": image.width,
                "height": image.height,
            }
        finally:
            image.close()

    def _attention_grid(self, input_width: int, input_height: int, patch_count: int) -> tuple[int, int]:
        patch_size = int(getattr(getattr(self._model, "config", None), "patch_size", 14) or 14)
        grid_width = max(input_width // patch_size, 1)
        grid_height = max(input_height // patch_size, 1)
        if grid_width * grid_height == patch_count:
            return grid_height, grid_width
        aspect = max(input_width / max(input_height, 1), 0.1)
        best_width = patch_count
        best_height = 1
        best_error = float("inf")
        for height in range(1, patch_count + 1):
            if patch_count % height != 0:
                continue
            width = patch_count // height
            error = abs(width / max(height, 1) - aspect)
            if error < best_error:
                best_width = width
                best_height = height
                best_error = error
        return best_height, best_width
