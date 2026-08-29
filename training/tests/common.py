from __future__ import annotations

import base64
from io import BytesIO
from typing import Any, Dict

from PIL import Image


def sample_vision_observation(width: int = 64, height: int = 48) -> Dict[str, Any]:
    image = Image.new("RGB", (width, height), (35, 120, 210))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=75)
    image.close()
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "kind": "rgb_image",
        "source": "screen",
        "width": width,
        "height": height,
        "channels": "rgb",
        "mimeType": "image/jpeg",
        "dataUrl": f"data:image/jpeg;base64,{encoded}",
    }


def sample_state(
    frame: int = 0,
    time_seconds: float = 0.0,
    *,
    started: bool = False,
    finished: bool = False,
    x: float = 2.0,
    z: float = 4.0,
) -> Dict[str, Any]:
    return {
        "active": True,
        "frame": frame,
        "started": started,
        "finished": finished,
        "timeSeconds": time_seconds,
        "checkpointIndex": 1,
        "totalCheckpoints": 4,
        "position": {"x": x, "y": 1.0, "z": z},
        "quaternion": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        "linearVelocity": {"x": 3.0, "y": 0.25, "z": 18.0},
        "speedKmh": 68.0,
        "heightAboveGround": 0.45,
        "distanceToCurrentCheckpoint": 72.0,
        "distanceToFinish": 250.0,
        "wheelState": [
            {"inContact": True, "skidInfo": 0.15},
            {"inContact": True, "skidInfo": 0.25},
            {"inContact": False, "skidInfo": 0.5},
        ],
        "collisionImpulses": [],
        "nextCheckpointDetectors": [
            {
                "rotation": 0.0,
                "center": {"x": 12.0, "y": 1.0, "z": 44.0},
                "size": {"x": 14.0, "y": 5.0, "z": 1.0},
            }
        ],
        "finishDetectors": [],
        "sensors": [{"normalizedDistance": value} for value in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)],
        "controls": {
            "applied": {"up": True, "right": False, "down": False, "left": True},
        },
    }


def sample_track() -> Dict[str, Any]:
    detector = {
        "rotation": 0.0,
        "center": {"x": 12.0, "y": 1.0, "z": 44.0},
        "size": {"x": 14.0, "y": 5.0, "z": 1.0},
    }
    return {
        "trackId": "test-track",
        "start": {
            "position": {"x": 0.0, "y": 1.0, "z": 0.0},
            "quaternion": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
        "checkpoints": [detector],
        "finishDetectors": [],
    }
