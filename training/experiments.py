from __future__ import annotations

import json
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict

import torch


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return str(value)


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default)
        handle.write("\n")
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)


class ExperimentRun:
    def __init__(self, base_dir: str | Path, launch_key: str | None, manifest: Dict[str, Any]) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_launch = "".join(character for character in str(launch_key or "manual") if character.isalnum() or character in "-_")[:48]
        self.run_id = f"{timestamp}-{safe_launch or 'manual'}"
        self.path = Path(base_dir) / self.run_id
        self.path.mkdir(parents=True, exist_ok=True)
        self.events_path = self.path / "events.jsonl"
        self.manifest_path = self.path / "manifest.json"
        _atomic_json(
            self.manifest_path,
            {
                **manifest,
                "runId": self.run_id,
                "startedAt": datetime.now(timezone.utc).isoformat(),
            },
        )

    def append(self, event: str, payload: Dict[str, Any]) -> None:
        record = {
            "at": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **payload,
        }
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":"), default=_json_default))
            handle.write("\n")


class CheckpointManager:
    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.directory = Path(checkpoint_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.directory / "latest.pt"
        self.best_path = self.directory / "best.pt"
        self.onnx_path = self.directory / "best-policy.onnx"

    def atomic_save(self, payload: Dict[str, Any], destination: Path) -> None:
        with tempfile.NamedTemporaryFile("wb", dir=self.directory, delete=False) as handle:
            temporary_path = Path(handle.name)
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def atomic_export_onnx(self, exporter: Callable[[Path], None]) -> None:
        with tempfile.NamedTemporaryFile("wb", suffix=".onnx", dir=self.directory, delete=False) as handle:
            temporary_path = Path(handle.name)
        try:
            exporter(temporary_path)
            os.replace(temporary_path, self.onnx_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def capture_rng(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            payload["cuda"] = torch.cuda.get_rng_state_all()
        return payload

    def restore_rng(self, payload: Dict[str, Any]) -> None:
        if "python" in payload:
            random.setstate(payload["python"])
        if "torch" in payload:
            torch.set_rng_state(payload["torch"])
        if "cuda" in payload and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["cuda"])
