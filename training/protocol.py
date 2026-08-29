from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Dict


PROTOCOL_VERSION = "polytrack-training-v2"


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class StepEnvelope:
    step_id: int
    state: Dict[str, Any]
    runtime: Dict[str, Any]
    extra_states: list[Dict[str, Any]]
    vision_observation: Dict[str, Any] | None


def _finite_number(value: Any, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ProtocolError(f"{field} must be a finite number")
    return float(value)


def validate_hello(payload: Dict[str, Any]) -> None:
    protocol = payload.get("protocol")
    if protocol != PROTOCOL_VERSION:
        raise ProtocolError(f"Unsupported protocol {protocol!r}; expected {PROTOCOL_VERSION!r}")
    if not isinstance(payload.get("config"), dict):
        raise ProtocolError("hello.config must be an object")
    if not isinstance(payload.get("state"), dict):
        raise ProtocolError("hello.state must be an object")
    validate_training_state(payload["state"])
    observation_mode = payload["config"].get("observationMode", "state")
    if observation_mode in {"vision", "hybrid"}:
        validate_vision_observation(payload.get("visionObservation"), "hello.visionObservation")


def validate_vision_observation(observation: Any, field: str = "visionObservation") -> None:
    if not isinstance(observation, dict):
        raise ProtocolError(f"{field} must be a rendered RGB image object")
    if observation.get("kind") != "rgb_image":
        raise ProtocolError(f"{field}.kind must be 'rgb_image'")
    data_url = observation.get("dataUrl")
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ProtocolError(f"{field}.dataUrl must be an image data URL")
    for dimension in ("width", "height"):
        value = observation.get(dimension)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value > 4096:
            raise ProtocolError(f"{field}.{dimension} must be a positive integer no larger than 4096")


def validate_training_state(state: Dict[str, Any], field: str = "state") -> None:
    if not isinstance(state, dict):
        raise ProtocolError(f"{field} must be an object")
    position = state.get("position")
    if not isinstance(position, dict):
        raise ProtocolError(f"{field}.position must be an object")
    for axis in ("x", "y", "z"):
        _finite_number(position.get(axis), f"{field}.position.{axis}")
    for vector_name, axes in (("quaternion", ("x", "y", "z", "w")), ("linearVelocity", ("x", "y", "z"))):
        vector = state.get(vector_name)
        if not isinstance(vector, dict):
            raise ProtocolError(f"{field}.{vector_name} must be an object")
        for axis in axes:
            _finite_number(vector.get(axis), f"{field}.{vector_name}.{axis}")
    _finite_number(state.get("frame", 0), f"{field}.frame")
    _finite_number(state.get("timeSeconds", 0), f"{field}.timeSeconds")
    for scalar in ("speedKmh", "heightAboveGround", "checkpointIndex", "totalCheckpoints"):
        _finite_number(state.get(scalar, 0), f"{field}.{scalar}")
    for optional_scalar in ("distanceToCurrentCheckpoint", "distanceToFinish"):
        value = state.get(optional_scalar)
        if value is not None:
            _finite_number(value, f"{field}.{optional_scalar}")
    sensors = state.get("sensors", [])
    if not isinstance(sensors, list):
        raise ProtocolError(f"{field}.sensors must be an array")
    for index, sensor in enumerate(sensors):
        if not isinstance(sensor, dict):
            raise ProtocolError(f"{field}.sensors[{index}] must be an object")
        _finite_number(sensor.get("normalizedDistance", 1), f"{field}.sensors[{index}].normalizedDistance")
    wheels = state.get("wheelState", [])
    if not isinstance(wheels, list):
        raise ProtocolError(f"{field}.wheelState must be an array")
    for index, wheel in enumerate(wheels[:4]):
        if not isinstance(wheel, dict):
            raise ProtocolError(f"{field}.wheelState[{index}] must be an object")
        _finite_number(wheel.get("skidInfo", 0), f"{field}.wheelState[{index}].skidInfo")


def parse_step(payload: Dict[str, Any]) -> StepEnvelope:
    protocol = payload.get("protocol")
    if protocol != PROTOCOL_VERSION:
        raise ProtocolError(f"Unsupported protocol {protocol!r}; expected {PROTOCOL_VERSION!r}")
    step_id = payload.get("stepId")
    if not isinstance(step_id, int) or isinstance(step_id, bool) or step_id < 0:
        raise ProtocolError("state.stepId must be a non-negative integer")
    state = payload.get("state")
    validate_training_state(state)
    runtime = payload.get("runtime") if isinstance(payload.get("runtime"), dict) else {}
    vision_observation = payload.get("visionObservation")
    if vision_observation is not None:
        validate_vision_observation(vision_observation)
    extra_states = payload.get("extraStates") if isinstance(payload.get("extraStates"), list) else []
    for index, entry in enumerate(extra_states):
        if not isinstance(entry, dict):
            raise ProtocolError(f"extraStates[{index}] must be an object")
        env_key = entry.get("envKey")
        if not isinstance(env_key, str) or not env_key:
            raise ProtocolError(f"extraStates[{index}].envKey must be a non-empty string")
        validate_training_state(entry.get("state"), f"extraStates[{index}].state")
        extra_vision = entry.get("visionObservation")
        if extra_vision is not None:
            validate_vision_observation(extra_vision, f"extraStates[{index}].visionObservation")
    return StepEnvelope(
        step_id=step_id,
        state=state,
        runtime=runtime,
        extra_states=extra_states,
        vision_observation=vision_observation,
    )


def environment_fingerprint(
    config: Dict[str, Any],
    track: Dict[str, Any],
    sensor_config: Dict[str, Any],
    observation_schema: str,
) -> str:
    payload = {
        "actionSpace": config.get("actionSpace"),
        "decisionFrames": config.get("decisionFrames"),
        "episodeTimeoutSeconds": config.get("episodeTimeoutSeconds"),
        "stallTimeoutSeconds": config.get("stallTimeoutSeconds"),
        "startTimeoutSeconds": config.get("startTimeoutSeconds"),
        "offTrackStepPenalty": config.get("offTrackStepPenalty"),
        "physicsVersion": config.get("physicsVersion"),
        "progressMode": config.get("progressMode"),
        "trajectoryReference": config.get("trajectoryReference"),
        "sensorConfig": sensor_config,
        "observationSchema": observation_schema,
        "track": {
            "trackId": track.get("trackId") or config.get("trackId"),
            "start": track.get("start"),
            "checkpoints": track.get("checkpoints"),
            "finishDetectors": track.get("finishDetectors"),
        },
    }
    observation_mode = config.get("observationMode", "state")
    if observation_mode in {"vision", "hybrid"}:
        payload["visualObservation"] = {
            "mode": observation_mode,
            "encoder": "scratch-cnn-v1",
            "width": config.get("visionWidth"),
            "height": config.get("visionHeight"),
            "memoryFrames": config.get("visionMemoryFrames"),
            "fitMode": config.get("visionFitMode"),
            "cropX": config.get("visionCropX"),
            "cropY": config.get("visionCropY"),
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]
