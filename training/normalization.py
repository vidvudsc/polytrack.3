from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable

import torch


@dataclass
class RunningNormalizer:
    size: int
    epsilon: float = 1e-5
    clip: float = 10.0
    passthrough_prefix: int = 0

    def __post_init__(self) -> None:
        self.passthrough_prefix = max(min(int(self.passthrough_prefix), int(self.size)), 0)
        self.count = 0
        self.mean = torch.zeros(self.size, dtype=torch.float64)
        self.m2 = torch.zeros(self.size, dtype=torch.float64)

    def _vector(self, values: Iterable[float] | torch.Tensor) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            vector = values.detach().reshape(-1).to(device="cpu", dtype=torch.float32)
        else:
            vector = torch.as_tensor(list(values), dtype=torch.float32)
        if vector.numel() != self.size:
            raise ValueError(f"Normalizer expected {self.size} values, received {vector.numel()}")
        return vector

    def update(self, values: Iterable[float] | torch.Tensor) -> None:
        raw_values = self._vector(values)
        if self.passthrough_prefix >= self.size:
            return
        sample = raw_values[self.passthrough_prefix :].to(torch.float64)
        self.count += 1
        mean = self.mean[self.passthrough_prefix :]
        m2 = self.m2[self.passthrough_prefix :]
        delta = sample - mean
        mean += delta / self.count
        m2 += delta * (sample - mean)

    @property
    def variance(self) -> torch.Tensor:
        if self.count < 2:
            return torch.ones(self.size, dtype=torch.float64)
        variance = torch.ones(self.size, dtype=torch.float64)
        variance[self.passthrough_prefix :] = torch.clamp(
            self.m2[self.passthrough_prefix :] / self.count,
            min=self.epsilon,
        )
        return variance

    def normalize(self, values: Iterable[float] | torch.Tensor) -> list[float] | torch.Tensor:
        return_tensor = isinstance(values, torch.Tensor)
        raw_values = self._vector(values)
        if self.passthrough_prefix >= self.size:
            return raw_values if return_tensor else raw_values.tolist()
        sample = raw_values[self.passthrough_prefix :].to(torch.float64)
        mean = self.mean[self.passthrough_prefix :]
        variance = self.variance[self.passthrough_prefix :]
        normalized = (sample - mean) / torch.sqrt(variance + self.epsilon)
        tail = torch.clamp(normalized, -self.clip, self.clip).to(torch.float32)
        result = torch.cat((raw_values[: self.passthrough_prefix], tail))
        return result if return_tensor else result.tolist()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "epsilon": self.epsilon,
            "clip": self.clip,
            "passthrough_prefix": self.passthrough_prefix,
            "count": self.count,
            "mean": self.mean.clone(),
            "m2": self.m2.clone(),
        }

    def load_state_dict(self, payload: Dict[str, Any]) -> None:
        if int(payload.get("size", -1)) != self.size:
            raise ValueError("Normalizer size does not match checkpoint")
        if int(payload.get("passthrough_prefix", 0)) != self.passthrough_prefix:
            raise ValueError("Normalizer passthrough prefix does not match checkpoint")
        self.epsilon = float(payload.get("epsilon", self.epsilon))
        self.clip = float(payload.get("clip", self.clip))
        self.count = int(payload.get("count", 0))
        self.mean = torch.as_tensor(payload.get("mean"), dtype=torch.float64).clone()
        self.m2 = torch.as_tensor(payload.get("m2"), dtype=torch.float64).clone()
