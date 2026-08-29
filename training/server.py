from __future__ import annotations

import argparse
import asyncio
import json
import errno
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic
from typing import Any, Dict
from urllib.parse import quote

import websockets
import torch
from websockets.exceptions import ConnectionClosed

from .actions import get_action_space
from .experiments import CheckpointManager, ExperimentRun
from .features import (
    OBSERVATION_SCHEMA_VERSION,
    VISION_OBSERVATION_SCHEMA_VERSION,
    flatten_speed_state,
    flatten_state,
    observation_feature_names,
    step_reward,
    wheel_contact_count,
)
from .normalization import RunningNormalizer
from .ppo import PPOAgent
from .progress import RouteProgressTracker, RouteProgressUpdate
from .protocol import PROTOCOL_VERSION, ProtocolError, environment_fingerprint, parse_step, validate_hello
from .telemetry import SpatialTelemetry
from .vision import (
    DEFAULT_VISION_HEIGHT,
    DEFAULT_VISION_MEMORY_FRAMES,
    DEFAULT_VISION_WIDTH,
    decode_vision_observation,
    vision_pixel_count,
)


def _safe_host(host: str) -> str:
    return "127.0.0.1" if host in {"0.0.0.0", "::"} else host


def build_dashboard_url(args: argparse.Namespace) -> str:
    host = _safe_host(args.dashboard_host or args.host)
    ws_host = _safe_host(args.host)
    ws_url = f"ws://{ws_host}:{args.port}"
    return f"http://{host}:{args.dashboard_port}/training/dashboard/index.html?ws={quote(ws_url, safe='')}"


def _min_time_scale() -> float:
    return 0.05


def _compact_json(value: Any, limit: int = 320) -> str:
    try:
        text = json.dumps(value, ensure_ascii=True, separators=(",", ":"), default=str)
    except TypeError:
        text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _trainer_log(message: str, **fields: Any) -> None:
    suffix = " ".join(
        f"{key}={_compact_json(value, 180)}"
        for key, value in fields.items()
        if value is not None
    )
    print(f"[trainer] {message}" + (f" {suffix}" if suffix else ""), flush=True)


@dataclass
class PendingTransition:
    observation: list[float] | torch.Tensor
    action: int
    log_prob: float
    value: float
    reward: float
    next_value: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class EpisodeOutcome:
    reason: str
    terminated: bool
    truncated: bool


@dataclass
class WorkerSession:
    worker_id: str
    config: Dict[str, Any] = field(default_factory=dict)
    track: Dict[str, Any] = field(default_factory=dict)
    sensor_config: Dict[str, Any] = field(default_factory=dict)
    previous_state: Dict[str, Any] | None = None
    previous_observation: list[float] | torch.Tensor | None = None
    previous_action: int | None = None
    previous_log_prob: float | None = None
    previous_value: float | None = None
    current_state: Dict[str, Any] | None = None
    current_observation: list[float] | torch.Tensor | None = None
    pending_rollout: list[PendingTransition] = field(default_factory=list)
    pending_reset: bool = False
    episode: int = 1
    episode_step: int = 0
    total_steps: int = 0
    episode_return: float = 0.0
    best_return: float = float("-inf")
    best_progress: float = float("-inf")
    last_progress_time: float = 0.0
    finished_runs: int = 0
    last_reset_reason: str = "startup"
    current_action_label: str = "idle"
    current_time_seconds: float = 0.0
    checkpoint_index: int = 0
    total_checkpoints: int = 0
    requested_time_scale: float = 1.0
    applied_time_scale: float = 1.0
    wall_fps: float = 0.0
    wall_decision_rate: float = 0.0
    sim_decision_rate: float = 0.0
    episode_started_at: float = field(default_factory=monotonic)
    parent_worker_id: str | None = None
    local_env_workers: Dict[str, str] = field(default_factory=dict)
    last_step_id: int = -1
    cached_step_response: Dict[str, Any] | None = None
    previous_collect: bool = True
    evaluation: bool = False
    evaluation_requested: bool = False
    environment_fingerprint: str | None = None
    vision_frame_history: deque[torch.Tensor] = field(default_factory=deque)
    route_progress: RouteProgressTracker = field(default_factory=RouteProgressTracker)
    progress_source: str = "checkpoint-exploration"


class TrainingCoordinator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.sessions: Dict[str, WorkerSession] = {}
        self.dashboard_clients: set[Any] = set()
        self.action_space_name = "bucket9"
        self.action_space = get_action_space(self.action_space_name)
        self.agent: PPOAgent | None = None
        self.config: Dict[str, Any] = {}
        self.track: Dict[str, Any] = {}
        self.sensor_config: Dict[str, Any] = {}
        self.next_worker_index = 1
        self.global_step = 0
        self.completed_episodes = 0
        self.finished_runs = 0
        self.updates = 0
        self.last_update_stats = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "explained_variance": 0.0,
        }
        self.checkpoints = CheckpointManager(args.checkpoint_dir)
        self.checkpoint_path = self.checkpoints.latest_path
        self.normalizer: RunningNormalizer | None = None
        self.environment_fingerprint: str | None = None
        self.feature_names: list[str] = []
        self.experiment: ExperimentRun | None = None
        self.telemetry = SpatialTelemetry(grid_size=args.heatmap_size)
        self.evaluation_pending = 0
        self.evaluation_returns: deque[float] = deque(maxlen=args.history_size)
        self.evaluation_lap_times: deque[float] = deque(maxlen=args.history_size)
        self.best_evaluation_return = float("-inf")
        self.best_evaluation_lap = float("inf")
        self.seed = int(args.seed)
        random.seed(self.seed)
        torch_seed = self.seed
        try:
            import torch

            torch.manual_seed(torch_seed)
        except ImportError:
            pass
        self.best_episode_return = float("-inf")
        self.episode_returns: deque[float] = deque(maxlen=args.history_size)
        self.best_return_history: deque[float] = deque(maxlen=args.history_size)
        self.mean_return_history: deque[float] = deque(maxlen=args.history_size)
        self.policy_loss_history: deque[float] = deque(maxlen=args.history_size)
        self.value_loss_history: deque[float] = deque(maxlen=args.history_size)
        self.entropy_history: deque[float] = deque(maxlen=args.history_size)
        self.lap_time_history: deque[float] = deque(maxlen=args.history_size)
        self.checkpoint_history: deque[float] = deque(maxlen=args.history_size)
        self.step_timestamps: deque[float] = deque(maxlen=1024)
        self.last_dashboard_push = 0.0
        self.dashboard_url = build_dashboard_url(args)
        self.current_launch_key: str | None = None
        self.force_fresh_agent_build = False
        self.best_checkpoint_pending = False
        self.learned_trajectory_reference: Dict[str, Any] | None = None
        self.learned_leg_references: Dict[str, Dict[str, Any]] = {}

    def _normalized_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        trajectory_reference = config.get("trajectoryReference") if isinstance(config.get("trajectoryReference"), dict) else None
        progress_mode = "trajectory" if config.get("progressMode") == "trajectory" and trajectory_reference is not None else "checkpoint"
        observation_mode = config.get("observationMode", "state")
        if observation_mode not in {"state", "vision", "hybrid"}:
            observation_mode = "state"
        vision_width = config.get("visionWidth", config.get("visionFeatureWidth", DEFAULT_VISION_WIDTH))
        vision_height = config.get("visionHeight", config.get("visionFeatureHeight", DEFAULT_VISION_HEIGHT))
        return {
            "actionSpace": config.get("actionSpace", "bucket9"),
            "trackName": config.get("trackName", "Track"),
            "trackId": config.get("trackId"),
            "launchKey": config.get("launchKey"),
            "serverUrl": config.get("serverUrl", "ws://127.0.0.1:8765"),
            "episodeTimeoutSeconds": float(config.get("episodeTimeoutSeconds", 30.0)),
            "stallTimeoutSeconds": max(float(config.get("stallTimeoutSeconds", 6.0)), 0.0),
            "startTimeoutSeconds": float(config.get("startTimeoutSeconds", 2.5)),
            "manualFallback": bool(config.get("manualFallback", False)),
            "offTrackStepPenalty": bool(config.get("offTrackStepPenalty", True)),
            "workerCount": max(int(config.get("workerCount", 1) or 1), 1),
            "timeScale": max(float(config.get("timeScale", 1.0) or 1.0), _min_time_scale()),
            "dashboardFocus": config.get("dashboardFocus", "best") if config.get("dashboardFocus") in {"all", "best"} else "best",
            "checkpointMode": config.get("checkpointMode", "fresh") if config.get("checkpointMode") in {"fresh", "resume"} else "fresh",
            "progressMode": progress_mode,
            "trajectoryReference": trajectory_reference if progress_mode == "trajectory" else None,
            "physicsVersion": str(config.get("physicsVersion", "polytrack-bundle-unknown")),
            "headless": bool(config.get("headless", False)),
            "decisionFrames": max(int(config.get("decisionFrames", 50) or 50), 1),
            "observationMode": observation_mode,
            "visionEncoder": "scratch-cnn-v1",
            "visionWidth": max(min(int(vision_width or DEFAULT_VISION_WIDTH), 320), 64),
            "visionHeight": max(min(int(vision_height or DEFAULT_VISION_HEIGHT), 240), 48),
            "visionMemoryFrames": max(
                min(int(config.get("visionMemoryFrames", DEFAULT_VISION_MEMORY_FRAMES) or DEFAULT_VISION_MEMORY_FRAMES), 4),
                1,
            ),
            "visionCaptureHz": max(min(float(config.get("visionCaptureHz", 10.0) or 10.0), 30.0), 2.0),
            "visionFitMode": config.get("visionFitMode", "cover") if config.get("visionFitMode") in {"cover", "contain", "stretch"} else "cover",
            "visionCropX": max(min(float(config.get("visionCropX", 0.5)), 1.0), 0.0),
            "visionCropY": max(min(float(config.get("visionCropY", 0.58)), 1.0), 0.0),
        }

    def _reset_dashboard_state(self) -> None:
        self.global_step = 0
        self.completed_episodes = 0
        self.finished_runs = 0
        self.updates = 0
        self.last_update_stats = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "explained_variance": 0.0,
        }
        self.best_episode_return = float("-inf")
        self.episode_returns.clear()
        self.best_return_history.clear()
        self.mean_return_history.clear()
        self.policy_loss_history.clear()
        self.value_loss_history.clear()
        self.entropy_history.clear()
        self.lap_time_history.clear()
        self.checkpoint_history.clear()
        self.step_timestamps.clear()
        self.evaluation_returns.clear()
        self.evaluation_lap_times.clear()
        self.best_evaluation_return = float("-inf")
        self.best_evaluation_lap = float("inf")
        self.evaluation_pending = 0
        self.telemetry.reset()
        self.best_checkpoint_pending = False
        self.learned_trajectory_reference = None
        self.learned_leg_references.clear()

    def _current_sessions(self) -> list[WorkerSession]:
        if not isinstance(self.current_launch_key, str) or not self.current_launch_key:
            return list(self.sessions.values())
        matched = [session for session in self.sessions.values() if session.config.get("launchKey") == self.current_launch_key]
        return matched if matched else list(self.sessions.values())

    def _maybe_reset_for_new_launch(self, session: WorkerSession) -> None:
        launch_key = session.config.get("launchKey")
        if not isinstance(launch_key, str) or not launch_key:
            return
        if launch_key == self.current_launch_key:
            return
        self._reset_dashboard_state()
        self.current_launch_key = launch_key
        self.force_fresh_agent_build = session.config.get("checkpointMode") == "fresh"
        self.agent = None
        self.normalizer = None
        self.environment_fingerprint = None
        self.experiment = None
        for active_session in self.sessions.values():
            if active_session is session or active_session.config.get("launchKey") == launch_key:
                continue
            active_session.pending_rollout.clear()
            active_session.previous_state = None
            active_session.previous_observation = None
            active_session.previous_action = None
            active_session.previous_log_prob = None
            active_session.previous_value = None
            active_session.vision_frame_history.clear()
            active_session.route_progress.reset()

    def _observation_schema(self, config: Dict[str, Any]) -> str:
        if config.get("observationMode", "state") in {"vision", "hybrid"}:
            return VISION_OBSERVATION_SCHEMA_VERSION
        return OBSERVATION_SCHEMA_VERSION

    def _start_experiment(self, session: WorkerSession) -> None:
        self.experiment = ExperimentRun(
            self.args.run_dir,
            session.config.get("launchKey"),
            {
                "config": session.config,
                "track": session.track,
                "sensorConfig": session.sensor_config,
                "environmentFingerprint": session.environment_fingerprint,
                "observationSchema": self._observation_schema(session.config),
                "seed": self.seed,
            },
        )

    def _checkpoint_payload(self) -> Dict[str, Any]:
        if self.agent is None or self.normalizer is None:
            raise RuntimeError("Cannot checkpoint before the agent is initialized")
        return {
            "formatVersion": 2,
            "environmentFingerprint": self.environment_fingerprint,
            "observationSchema": self._observation_schema(self.config),
            "featureNames": self.feature_names,
            "agent": self.agent.checkpoint_state(),
            "normalizer": self.normalizer.state_dict(),
            "rng": self.checkpoints.capture_rng(),
            "trainer": {
                "globalStep": self.global_step,
                "completedEpisodes": self.completed_episodes,
                "updates": self.updates,
                "bestEpisodeReturn": self.best_episode_return,
                "learnedTrajectoryReference": self.learned_trajectory_reference,
                "learnedLegReferences": self.learned_leg_references,
            },
            "config": self.config,
            "track": self.track,
        }

    def _save_checkpoint(self, best: bool = False) -> None:
        if self.agent is None or self.normalizer is None:
            return
        payload = self._checkpoint_payload()
        self.checkpoints.atomic_save(payload, self.checkpoints.latest_path)
        if best:
            self.checkpoints.atomic_save(payload, self.checkpoints.best_path)
        if best and self.config.get("observationMode", "state") == "state":
            try:
                self.checkpoints.atomic_export_onnx(
                    lambda destination: self.agent.export_onnx(
                        str(destination),
                        observation_mean=self.normalizer.mean,
                        observation_variance=self.normalizer.variance,
                        epsilon=self.normalizer.epsilon,
                        clip=self.normalizer.clip,
                        passthrough_prefix=self.normalizer.passthrough_prefix,
                    )
                )
            except Exception as error:
                _trainer_log("onnx_export_error", error=str(error))

    def _build_agent(self, observation_size: int, config: Dict[str, Any] | None = None) -> None:
        if self.environment_fingerprint is None:
            raise RuntimeError("Environment fingerprint must be established before building the agent")
        active_config = config or self.config or {"observationMode": "state"}
        observation_mode = active_config.get("observationMode", "state")
        visual = observation_mode in {"vision", "hybrid"}
        image_width = int(active_config.get("visionWidth", DEFAULT_VISION_WIDTH)) if visual else 0
        image_height = int(active_config.get("visionHeight", DEFAULT_VISION_HEIGHT)) if visual else 0
        frame_stack = int(active_config.get("visionMemoryFrames", DEFAULT_VISION_MEMORY_FRAMES)) if visual else 1
        extra_obs_dim = len(flatten_speed_state({})) if observation_mode == "hybrid" else 0
        passthrough_prefix = vision_pixel_count(image_width, image_height, frame_stack) if visual else 0
        self.agent = PPOAgent(
            obs_dim=observation_size,
            act_dim=len(self.action_space),
            hidden_size=self.args.hidden_size,
            learning_rate=self.args.learning_rate,
            gamma=self.args.gamma,
            gae_lambda=self.args.gae_lambda,
            clip_ratio=self.args.clip_ratio,
            train_epochs=self.args.train_epochs,
            batch_size=self.args.batch_size,
            device=self.args.device,
            seed=self.seed,
            encoder_type="cnn" if visual else "mlp",
            image_width=image_width,
            image_height=image_height,
            frame_stack=frame_stack,
            extra_obs_dim=extra_obs_dim,
            target_kl=self.args.target_kl,
        )
        self.normalizer = RunningNormalizer(observation_size, passthrough_prefix=passthrough_prefix)
        if not self.force_fresh_agent_build and self.checkpoint_path.exists():
            import torch

            payload = torch.load(self.checkpoint_path, map_location=self.agent.device, weights_only=False)
            if int(payload.get("formatVersion", 0)) != 2:
                raise ValueError("Checkpoint uses the legacy format; start a fresh policy or migrate it explicitly")
            if payload.get("environmentFingerprint") != self.environment_fingerprint:
                raise ValueError(
                    "Checkpoint environment fingerprint does not match the current physics, track, sensors, and action schema"
                )
            self.agent.load_checkpoint_state(payload["agent"])
            self.normalizer.load_state_dict(payload["normalizer"])
            self.checkpoints.restore_rng(payload.get("rng", {}))
            trainer_state = payload.get("trainer", {})
            self.global_step = int(trainer_state.get("globalStep", 0))
            self.completed_episodes = int(trainer_state.get("completedEpisodes", 0))
            self.updates = int(trainer_state.get("updates", 0))
            self.best_episode_return = float(trainer_state.get("bestEpisodeReturn", float("-inf")))
            learned_reference = trainer_state.get("learnedTrajectoryReference")
            self.learned_trajectory_reference = learned_reference if isinstance(learned_reference, dict) else None
            learned_legs = trainer_state.get("learnedLegReferences")
            self.learned_leg_references = {
                str(key): reference
                for key, reference in learned_legs.items()
                if str(key).isdigit() and isinstance(reference, dict)
            } if isinstance(learned_legs, dict) else {}
        self.force_fresh_agent_build = False

    def _update_runtime_metrics(self, session: WorkerSession, payload: Dict[str, Any]) -> None:
        runtime = payload.get("runtime")
        if not isinstance(runtime, dict):
            return
        if isinstance(runtime.get("requestedTimeScale"), (int, float)):
            session.requested_time_scale = max(float(runtime["requestedTimeScale"]), _min_time_scale())
        if isinstance(runtime.get("appliedTimeScale"), (int, float)):
            session.applied_time_scale = max(float(runtime["appliedTimeScale"]), 0.0)
        if isinstance(runtime.get("wallFps"), (int, float)):
            session.wall_fps = max(float(runtime["wallFps"]), 0.0)
        if isinstance(runtime.get("wallDecisionRate"), (int, float)):
            session.wall_decision_rate = max(float(runtime["wallDecisionRate"]), 0.0)
        if isinstance(runtime.get("simDecisionRate"), (int, float)):
            session.sim_decision_rate = max(float(runtime["simDecisionRate"]), 0.0)

    def _is_stale_launch(self, session: WorkerSession) -> bool:
        session_launch = session.config.get("launchKey")
        return (
            isinstance(self.current_launch_key, str)
            and bool(self.current_launch_key)
            and isinstance(session_launch, str)
            and bool(session_launch)
            and session_launch != self.current_launch_key
        )

    def create_session(self) -> WorkerSession:
        worker_id = f"car-{self.next_worker_index:02d}"
        self.next_worker_index += 1
        session = WorkerSession(worker_id=worker_id)
        self.sessions[worker_id] = session
        return session

    def _ensure_local_env_session(self, parent_session: WorkerSession, env_key: str) -> WorkerSession:
        worker_id = parent_session.local_env_workers.get(env_key)
        session = self.sessions.get(worker_id) if worker_id is not None else None
        if session is None:
            session = self.create_session()
            session.parent_worker_id = parent_session.worker_id
            parent_session.local_env_workers[env_key] = session.worker_id
        session.config = dict(parent_session.config)
        session.track = dict(parent_session.track)
        session.sensor_config = dict(parent_session.sensor_config)
        session.environment_fingerprint = parent_session.environment_fingerprint
        session.requested_time_scale = parent_session.requested_time_scale
        session.applied_time_scale = parent_session.applied_time_scale
        session.wall_fps = parent_session.wall_fps
        session.wall_decision_rate = parent_session.wall_decision_rate
        session.sim_decision_rate = parent_session.sim_decision_rate
        return session

    def _drop_local_env_session(self, parent_session: WorkerSession, env_key: str) -> WorkerSession | None:
        worker_id = parent_session.local_env_workers.pop(env_key, None)
        if worker_id is None:
            return None
        return self.sessions.pop(worker_id, None)

    def _assert_compatible_run(
        self,
        config: Dict[str, Any],
        track: Dict[str, Any],
        sensor_config: Dict[str, Any],
        observation_size: int,
    ) -> None:
        incoming_fingerprint = environment_fingerprint(
            config,
            track,
            sensor_config,
            self._observation_schema(config),
        )
        if self.agent is None:
            self.action_space_name = config["actionSpace"]
            self.action_space = get_action_space(self.action_space_name)
            self.config = dict(config)
            self.track = dict(track)
            self.sensor_config = dict(sensor_config)
            if config.get("observationMode", "state") == "state":
                sensor_count = max(observation_size - 28, 0)
                self.feature_names = observation_feature_names(sensor_count)
            else:
                frame_shape = (
                    f"{config.get('visionMemoryFrames', DEFAULT_VISION_MEMORY_FRAMES)}x"
                    f"{config.get('visionHeight', DEFAULT_VISION_HEIGHT)}x"
                    f"{config.get('visionWidth', DEFAULT_VISION_WIDTH)}xRGB"
                )
                self.feature_names = [f"pixels[{frame_shape}]"]
                if config.get("observationMode") == "hybrid":
                    self.feature_names.append("speed")
            self.environment_fingerprint = incoming_fingerprint
            self._build_agent(observation_size, config)
            return

        active_other_workers = sum(1 for session in self._current_sessions() if session.config) > 1
        if self.agent.obs_dim != observation_size or self.action_space_name != config["actionSpace"]:
            raise ValueError("All workers in a launch must share the same observation and action space")

        active_track_id = self.track.get("trackId") or self.config.get("trackId")
        incoming_track_id = track.get("trackId") or config.get("trackId")
        if active_other_workers and active_track_id is not None and incoming_track_id is not None and active_track_id != incoming_track_id:
            raise ValueError("All connected workers must train the same track")

        if self.environment_fingerprint is not None and incoming_fingerprint != self.environment_fingerprint:
            raise ValueError("All workers must share the same physics, track, sensors, and observation configuration")

        self.config.update(config)
        self.track = dict(track or self.track)
        self.sensor_config = dict(sensor_config)

    def _raw_observation(
        self,
        session: WorkerSession,
        state: Dict[str, Any],
        vision_observation: Dict[str, Any] | None = None,
    ) -> list[float] | torch.Tensor:
        mode = session.config.get("observationMode", "state")
        if mode == "state":
            return flatten_state(state)
        width = int(session.config.get("visionWidth", DEFAULT_VISION_WIDTH))
        height = int(session.config.get("visionHeight", DEFAULT_VISION_HEIGHT))
        memory_frames = int(session.config.get("visionMemoryFrames", DEFAULT_VISION_MEMORY_FRAMES))
        frame = decode_vision_observation(vision_observation, width=width, height=height)
        session.vision_frame_history.append(frame)
        while len(session.vision_frame_history) > memory_frames:
            session.vision_frame_history.popleft()
        frames = list(session.vision_frame_history)
        while len(frames) < memory_frames:
            frames.insert(0, frames[0])
        pixels = torch.cat(tuple(frames[-memory_frames:]))
        if mode == "hybrid":
            pixels = torch.cat((pixels, torch.as_tensor(flatten_speed_state(state), dtype=torch.float32)))
        return pixels

    def _observation(
        self,
        session: WorkerSession,
        state: Dict[str, Any],
        vision_observation: Dict[str, Any] | None = None,
    ) -> list[float] | torch.Tensor:
        if self.normalizer is None:
            raise RuntimeError("Trainer received state before observation normalizer initialization")
        raw_observation = self._raw_observation(session, state, vision_observation)
        if len(raw_observation) != self.normalizer.size:
            raise ValueError(
                f"Observation changed from {self.normalizer.size} to {len(raw_observation)} features during the launch"
            )
        if not session.evaluation:
            self.normalizer.update(raw_observation)
        return self.normalizer.normalize(raw_observation)

    def _route_reference(self, session: WorkerSession) -> Dict[str, Any] | None:
        configured = session.config.get("trajectoryReference")
        if isinstance(configured, dict):
            return configured
        if self.learned_trajectory_reference is not None:
            return self.learned_trajectory_reference
        return self.learned_leg_references.get(str(max(session.checkpoint_index, 0)))

    def _learn_completed_leg(self, session: WorkerSession, checkpoint_index: int) -> None:
        candidate = self.telemetry.completed_leg_reference(session.worker_id, checkpoint_index)
        if candidate is None:
            return
        key = str(checkpoint_index)
        previous = self.learned_leg_references.get(key)
        candidate_duration = float(candidate.get("duration", float("inf")))
        previous_duration = float(previous.get("duration", float("inf"))) if previous is not None else float("inf")
        if previous is not None and candidate_duration >= previous_duration:
            return
        self.learned_leg_references[key] = candidate
        if self.experiment is not None:
            self.experiment.append(
                "learned_checkpoint_leg",
                {
                    "workerId": session.worker_id,
                    "checkpointIndex": checkpoint_index,
                    "duration": candidate_duration,
                    "length": candidate.get("length"),
                    "points": len(candidate.get("points", [])),
                },
            )

    def _observe_route_progress(self, session: WorkerSession, state: Dict[str, Any]) -> RouteProgressUpdate:
        previous_checkpoint = session.route_progress.checkpoint_index
        update = session.route_progress.observe(state, self._route_reference(session))
        current_checkpoint = session.route_progress.checkpoint_index
        if previous_checkpoint >= 0 and current_checkpoint > previous_checkpoint:
            self._learn_completed_leg(session, previous_checkpoint)
        session.progress_source = update.source
        if update.score > session.best_progress:
            session.best_progress = update.score
        if update.meaningful_progress:
            session.last_progress_time = float(state.get("timeSeconds", 0.0))
        return update

    def _terminal_outcome(self, session: WorkerSession, state: Dict[str, Any]) -> EpisodeOutcome | None:
        if bool(state.get("finished")):
            return EpisodeOutcome("finished", terminated=True, truncated=False)
        if float(state.get("position", {}).get("y", 0.0)) < -20.0:
            return EpisodeOutcome("fell", terminated=True, truncated=False)
        if not bool(state.get("started")):
            if monotonic() - session.episode_started_at >= session.config["startTimeoutSeconds"]:
                return EpisodeOutcome("did_not_start", terminated=True, truncated=False)
            return None
        if bool(state.get("started")):
            current_time = float(state.get("timeSeconds", 0.0))
            seconds_since_progress = current_time - session.last_progress_time
            if (
                current_time >= 4.0
                and wheel_contact_count(state) == 0
                and float(state.get("heightAboveGround", 0.0)) > 8.0
                and seconds_since_progress >= 3.0
            ):
                return EpisodeOutcome("off_track", terminated=True, truncated=False)
            if current_time >= session.config["episodeTimeoutSeconds"]:
                return EpisodeOutcome("timeout", terminated=False, truncated=True)
            stall_timeout = float(session.config.get("stallTimeoutSeconds", 0.0))
            if stall_timeout > 0.0 and seconds_since_progress >= stall_timeout:
                return EpisodeOutcome("stall", terminated=False, truncated=True)
        return None

    def _terminal_bonus(self, reason: str | None, state: Dict[str, Any] | None = None) -> float:
        if reason == "finished":
            return 400.0
        if reason in {"fell", "off_track"}:
            return -25.0
        return 0.0

    def _reset_session_episode(self, session: WorkerSession, reason: str) -> None:
        was_evaluation = session.evaluation
        _trainer_log(
            "episode_reset",
            worker_id=session.worker_id,
            reason=reason,
            episode=session.episode,
            episode_step=session.episode_step,
            total_steps=session.total_steps,
            episode_return=round(session.episode_return, 4),
            checkpoint_index=session.checkpoint_index,
            time_seconds=round(session.current_time_seconds, 4),
        )
        session.pending_reset = True
        session.episode += 1
        session.episode_step = 0
        session.episode_return = 0.0
        session.best_progress = float("-inf")
        session.last_progress_time = 0.0
        session.previous_state = None
        session.route_progress.reset()
        session.progress_source = "checkpoint-exploration"
        session.previous_observation = None
        session.previous_action = None
        session.previous_log_prob = None
        session.previous_value = None
        session.previous_collect = True
        session.vision_frame_history.clear()
        session.current_action_label = "idle"
        session.last_reset_reason = reason
        session.episode_started_at = monotonic()
        session.evaluation = False
        if was_evaluation and self.evaluation_pending > 0 and session.parent_worker_id is None:
            session.evaluation = True
            self.evaluation_pending -= 1
        elif session.evaluation_requested and session.parent_worker_id is None:
            session.evaluation_requested = False
            session.evaluation = True
            self.evaluation_pending = max(self.evaluation_pending - 1, 0)

    def _rollout_fill(self) -> int:
        return sum(len(session.pending_rollout) for session in self._current_sessions())

    def _record_episode(self, session: WorkerSession, reason: str) -> bool:
        progress = session.best_progress if session.best_progress != float("-inf") else 0.0
        finished = reason == "finished"
        lap_time = max(float(session.current_time_seconds), 0.0) if finished else None
        self.telemetry.complete_episode(
            session.worker_id,
            session.episode,
            session.episode_return,
            progress,
            finished,
            lap_time,
            reason,
            evaluation=session.evaluation,
        )
        if finished:
            learned_reference = self.telemetry.best_finished_reference()
            previous_lap = (
                float(self.learned_trajectory_reference.get("lapTime"))
                if isinstance(self.learned_trajectory_reference, dict)
                and isinstance(self.learned_trajectory_reference.get("lapTime"), (int, float))
                else float("inf")
            )
            candidate_lap = (
                float(learned_reference.get("lapTime"))
                if isinstance(learned_reference, dict) and isinstance(learned_reference.get("lapTime"), (int, float))
                else float("inf")
            )
            if learned_reference is not None and (self.learned_trajectory_reference is None or candidate_lap < previous_lap):
                self.learned_trajectory_reference = learned_reference
                if self.experiment is not None:
                    self.experiment.append(
                        "learned_route_reference",
                        {
                            "workerId": learned_reference.get("workerId"),
                            "episode": learned_reference.get("episode"),
                            "lapTime": learned_reference.get("lapTime"),
                            "points": len(learned_reference.get("points", [])),
                        },
                    )
        if session.evaluation:
            self.evaluation_returns.append(session.episode_return)
            if lap_time is not None:
                self.evaluation_lap_times.append(lap_time)
            previous_best = self.best_evaluation_return
            self.best_evaluation_return = max(self.best_evaluation_return, session.episode_return)
            if lap_time is not None:
                self.best_evaluation_lap = min(self.best_evaluation_lap, lap_time)
            if self.experiment is not None:
                self.experiment.append(
                    "evaluation_episode",
                    {
                        "workerId": session.worker_id,
                        "episode": session.episode,
                        "return": session.episode_return,
                        "progress": progress,
                        "lapTime": lap_time,
                        "reason": reason,
                    },
                )
            is_best = self.best_evaluation_return > previous_best
            self.best_checkpoint_pending = self.best_checkpoint_pending or is_best
            return is_best
        self.completed_episodes += 1
        previous_best = self.best_episode_return
        self.best_episode_return = max(previous_best, session.episode_return)
        self.episode_returns.append(session.episode_return)
        self.best_return_history.append(self.best_episode_return if self.best_episode_return != float("-inf") else 0.0)
        mean_return = sum(self.episode_returns) / len(self.episode_returns) if self.episode_returns else 0.0
        self.mean_return_history.append(mean_return)
        self.checkpoint_history.append(max(int(session.checkpoint_index), 0))
        if lap_time is not None:
            self.lap_time_history.append(lap_time)
        if self.experiment is not None:
            self.experiment.append(
                "training_episode",
                {
                    "workerId": session.worker_id,
                    "episode": session.episode,
                    "return": session.episode_return,
                    "progress": progress,
                    "checkpointIndex": session.checkpoint_index,
                    "lapTime": lap_time,
                    "reason": reason,
                },
            )
        is_best = self.best_episode_return > previous_best
        self.best_checkpoint_pending = self.best_checkpoint_pending or is_best
        return is_best

    def _schedule_evaluation(self) -> None:
        if self.args.eval_every <= 0 or self.updates % self.args.eval_every != 0:
            return
        self.evaluation_pending += max(self.args.eval_episodes, 1)
        candidates = [session for session in self._current_sessions() if session.parent_worker_id is None]
        if not candidates:
            return
        target = self._best_worker() or candidates[0]
        if target.parent_worker_id is not None:
            target = candidates[0]
        if target.pending_reset and not target.evaluation:
            target.evaluation = True
            self.evaluation_pending = max(self.evaluation_pending - 1, 0)
        else:
            target.evaluation_requested = True

    def _record_update(self) -> None:
        self.policy_loss_history.append(float(self.last_update_stats.get("policy_loss", 0.0)))
        self.value_loss_history.append(float(self.last_update_stats.get("value_loss", 0.0)))
        self.entropy_history.append(float(self.last_update_stats.get("entropy", 0.0)))

    def _steps_per_second(self) -> float:
        if len(self.step_timestamps) < 2:
            return 0.0
        elapsed = self.step_timestamps[-1] - self.step_timestamps[0]
        if elapsed <= 1e-6:
            return 0.0
        return (len(self.step_timestamps) - 1) / elapsed

    def _best_worker(self) -> WorkerSession | None:
        sessions = self._current_sessions()
        if not sessions:
            return None
        return max(
            sessions,
            key=lambda session: (
                session.best_return if session.best_return != float("-inf") else float("-inf"),
                session.episode_return,
                session.total_steps,
            ),
        )

    def _cluster_status(self) -> Dict[str, Any]:
        best_worker = self._best_worker()
        recent_mean = sum(self.episode_returns) / len(self.episode_returns) if self.episode_returns else 0.0
        cluster_sessions = self._current_sessions()
        runtime_sessions = [session for session in cluster_sessions if session.config]
        total_checkpoints = max((session.total_checkpoints for session in cluster_sessions), default=0)
        best_checkpoint = max(
            [int(value) for value in self.checkpoint_history] + [session.checkpoint_index for session in cluster_sessions] + [0]
        )
        best_lap_time = min(self.lap_time_history) if self.lap_time_history else None
        applied_scale = (
            sum(session.applied_time_scale for session in runtime_sessions) / len(runtime_sessions)
            if runtime_sessions
            else self.config.get("timeScale", 1.0)
        )
        wall_decision_rate = (
            sum(session.wall_decision_rate for session in runtime_sessions) / len(runtime_sessions)
            if runtime_sessions
            else 0.0
        )
        sim_decision_rate = (
            sum(session.sim_decision_rate for session in runtime_sessions) / len(runtime_sessions)
            if runtime_sessions
            else 0.0
        )
        return {
            "trackName": self.config.get("trackName", "Track"),
            "trackId": self.track.get("trackId") or self.config.get("trackId"),
            "actionSpace": self.action_space_name,
            "observationMode": self.config.get("observationMode", "state"),
            "observationEncoder": (
                self.config.get("visionEncoder", "scratch-cnn-v1")
                if self.config.get("observationMode") in {"vision", "hybrid"}
                else "state-mlp"
            ),
            "visionWidth": self.config.get("visionWidth") if self.config.get("observationMode") in {"vision", "hybrid"} else None,
            "visionHeight": self.config.get("visionHeight") if self.config.get("observationMode") in {"vision", "hybrid"} else None,
            "visionMemoryFrames": self.config.get("visionMemoryFrames") if self.config.get("observationMode") in {"vision", "hybrid"} else None,
            "connectedWorkers": len(cluster_sessions),
            "targetWorkers": self.config.get("workerCount", len(cluster_sessions) or 1),
            "totalCheckpoints": total_checkpoints,
            "timeScale": self.config.get("timeScale", 1.0),
            "appliedTimeScale": applied_scale,
            "dashboardFocus": self.config.get("dashboardFocus", "best"),
            "globalStep": self.global_step,
            "updates": self.updates,
            "rolloutFill": self._rollout_fill(),
            "rolloutTarget": self.args.rollout_steps,
            "finishedRuns": self.finished_runs,
            "completedEpisodes": self.completed_episodes,
            "bestEpisodeReturn": self.best_episode_return if self.best_episode_return != float("-inf") else 0.0,
            "meanEpisodeReturn": recent_mean,
            "bestLapTime": best_lap_time,
            "bestCheckpoint": best_checkpoint,
            "stepsPerSecond": self._steps_per_second(),
            "wallDecisionRate": wall_decision_rate,
            "simDecisionRate": sim_decision_rate,
            "bestWorkerId": best_worker.worker_id if best_worker is not None else None,
            "dashboardUrl": self.dashboard_url,
            "policyLoss": self.last_update_stats.get("policy_loss"),
            "valueLoss": self.last_update_stats.get("value_loss"),
            "entropy": self.last_update_stats.get("entropy"),
            "approxKl": self.last_update_stats.get("approx_kl"),
            "clipFraction": self.last_update_stats.get("clip_fraction"),
            "explainedVariance": self.last_update_stats.get("explained_variance"),
            "policyVersion": self.agent.policy_version if self.agent is not None else 0,
            "environmentFingerprint": self.environment_fingerprint,
            "progressSource": best_worker.progress_source if best_worker is not None else "checkpoint-exploration",
            "runId": self.experiment.run_id if self.experiment is not None else None,
            "evaluationEpisodes": len(self.evaluation_returns),
            "evaluationMeanReturn": (
                sum(self.evaluation_returns) / len(self.evaluation_returns) if self.evaluation_returns else None
            ),
            "bestEvaluationReturn": (
                self.best_evaluation_return if self.best_evaluation_return != float("-inf") else None
            ),
            "bestEvaluationLap": self.best_evaluation_lap if self.best_evaluation_lap != float("inf") else None,
        }

    def _worker_card(self, session: WorkerSession) -> Dict[str, Any]:
        return {
            "workerId": session.worker_id,
            "episode": session.episode,
            "episodeStep": session.episode_step,
            "totalSteps": session.total_steps,
            "episodeReturn": session.episode_return,
            "bestReturn": session.best_return if session.best_return != float("-inf") else 0.0,
            "action": session.current_action_label,
            "lastResetReason": session.last_reset_reason,
            "checkpointIndex": session.checkpoint_index,
            "totalCheckpoints": session.total_checkpoints,
            "timeSeconds": session.current_time_seconds,
            "bestProgress": session.best_progress if session.best_progress != float("-inf") else 0.0,
            "progressSource": session.progress_source,
            "requestedTimeScale": session.requested_time_scale,
            "appliedTimeScale": session.applied_time_scale,
            "wallFps": session.wall_fps,
            "wallDecisionRate": session.wall_decision_rate,
            "simDecisionRate": session.sim_decision_rate,
            "evaluation": session.evaluation,
        }

    def _status_payload(self, session: WorkerSession) -> Dict[str, Any]:
        payload = self._cluster_status()
        payload.update(
            {
                "trainer": "ppo",
                "workerId": session.worker_id,
                "episode": session.episode,
                "episodeStep": session.episode_step,
                "workerStep": session.total_steps,
                "episodeReturn": session.episode_return,
                "bestReturn": session.best_return if session.best_return != float("-inf") else 0.0,
                "action": session.current_action_label,
                "lastResetReason": session.last_reset_reason,
                "checkpointIndex": session.checkpoint_index,
                "totalCheckpoints": session.total_checkpoints,
                "finishedRuns": session.finished_runs,
                "workerBestProgress": session.best_progress if session.best_progress != float("-inf") else 0.0,
            }
        )
        return payload

    def _spatial_snapshot(self, best_worker_id: str | None) -> Dict[str, Any]:
        snapshot = self.telemetry.snapshot(self.track, best_worker_id)
        configured = self.config.get("trajectoryReference")
        if isinstance(configured, dict):
            guidance = [configured]
        elif self.learned_trajectory_reference is not None:
            guidance = [self.learned_trajectory_reference]
        else:
            guidance = [
                reference
                for _, reference in sorted(self.learned_leg_references.items(), key=lambda item: int(item[0]))
            ]
        snapshot["routeGuidance"] = guidance
        return snapshot

    def _dashboard_payload(self) -> Dict[str, Any]:
        cluster = self._cluster_status()
        cluster.update(
            {
                "workers": [self._worker_card(session) for session in sorted(self._current_sessions(), key=lambda item: item.worker_id)],
                "episodeHistory": list(self.episode_returns),
                "bestHistory": list(self.best_return_history),
                "meanHistory": list(self.mean_return_history),
                "policyLossHistory": list(self.policy_loss_history),
                "valueLossHistory": list(self.value_loss_history),
                "entropyHistory": list(self.entropy_history),
                "lapTimeHistory": list(self.lap_time_history),
                "checkpointHistory": list(self.checkpoint_history),
                "evaluationReturnHistory": list(self.evaluation_returns),
                "evaluationLapHistory": list(self.evaluation_lap_times),
                "spatial": self._spatial_snapshot(cluster.get("bestWorkerId")),
            }
        )
        return {"type": "dashboard_status", "status": cluster}

    def _launch_action_index(self) -> int:
        for index, action in enumerate(self.action_space):
            if action.get("label") == "throttle":
                return index
        return 0

    def _select_action(
        self, session: WorkerSession, state: Dict[str, Any], observation: list[float] | torch.Tensor
    ) -> tuple[int, float, float, bool]:
        if self.agent is None:
            raise RuntimeError("Trainer received action selection before agent initialization")

        if not bool(state.get("started")) and float(state.get("speedKmh", 0.0)) < 5.0:
            action_index = self._launch_action_index()
            log_prob, value = self.agent.action_log_prob_and_value(observation, action_index)
            return action_index, log_prob, value, False

        action_index, log_prob, value = self.agent.select_action(observation, deterministic=session.evaluation)
        return action_index, log_prob, value, not session.evaluation

    def _reselect_control(self, session: WorkerSession, result: Dict[str, Any]) -> None:
        if self.agent is None or bool(result.get("reset")):
            return
        if session.current_state is None or session.current_observation is None:
            return
        action_index, log_prob, value, collect = self._select_action(
            session,
            session.current_state,
            session.current_observation,
        )
        session.previous_state = session.current_state
        session.previous_observation = session.current_observation
        session.previous_action = action_index
        session.previous_log_prob = log_prob
        session.previous_value = value
        session.previous_collect = collect
        session.current_action_label = str(self.action_space[action_index]["label"])
        result["controls"] = self.action_space[action_index]["controls"]
        result["policyVersion"] = self.agent.policy_version
        result["evaluation"] = session.evaluation

    def _flush_session_rollout(self, session: WorkerSession) -> None:
        if self.agent is None or not session.pending_rollout:
            return

        next_advantage = 0.0
        computed: list[tuple[PendingTransition, float, float]] = []

        for transition in reversed(session.pending_rollout):
            bootstrap_mask = 0.0 if transition.terminated else 1.0
            continuation_mask = 0.0 if transition.terminated or transition.truncated else 1.0
            delta = transition.reward + self.agent.gamma * transition.next_value * bootstrap_mask - transition.value
            advantage = delta + self.agent.gamma * self.agent.gae_lambda * continuation_mask * next_advantage
            computed.append((transition, transition.value + advantage, advantage))
            next_advantage = advantage

        for transition, return_value, advantage in reversed(computed):
            self.agent.buffer.add(
                transition.observation,
                transition.action,
                transition.log_prob,
                return_value,
                advantage,
                transition.value,
            )

        session.pending_rollout.clear()

    async def _maybe_update(self, force: bool = False) -> bool:
        if self.agent is None:
            return False
        if not force and self._rollout_fill() < self.args.rollout_steps:
            return False

        for session in self._current_sessions():
            if not session.pending_rollout:
                continue
            self._flush_session_rollout(session)

        if len(self.agent.buffer) == 0:
            return False

        self.last_update_stats = self.agent.update()
        self.updates += 1
        self._record_update()
        self._schedule_evaluation()
        should_save = self.updates % self.args.save_every == 0 or self.best_checkpoint_pending
        if should_save:
            self._save_checkpoint(best=self.best_checkpoint_pending)
            self.best_checkpoint_pending = False
        if self.experiment is not None:
            self.experiment.append(
                "policy_update",
                {
                    "globalStep": self.global_step,
                    "updates": self.updates,
                    "policyVersion": self.agent.policy_version,
                    **self.last_update_stats,
                },
            )
        await self.broadcast_dashboard(force=True)
        return True

    async def broadcast_dashboard(self, force: bool = False) -> None:
        if not self.dashboard_clients:
            return
        now = monotonic()
        if not force and now - self.last_dashboard_push < self.args.dashboard_interval:
            return
        self.last_dashboard_push = now
        payload = json.dumps(self._dashboard_payload())
        stale: list[Any] = []
        for websocket in list(self.dashboard_clients):
            try:
                await websocket.send(payload)
            except ConnectionClosed:
                stale.append(websocket)
        for websocket in stale:
            self.dashboard_clients.discard(websocket)

    async def register_dashboard(self, websocket: Any) -> None:
        self.dashboard_clients.add(websocket)
        await websocket.send(json.dumps({"type": "dashboard_hello", "dashboardUrl": self.dashboard_url}))
        await websocket.send(json.dumps(self._dashboard_payload()))

    def unregister_dashboard(self, websocket: Any) -> None:
        self.dashboard_clients.discard(websocket)

    async def unregister_worker(self, session: WorkerSession) -> None:
        if session.worker_id not in self.sessions:
            return
        child_sessions: list[WorkerSession] = []
        for env_key in list(session.local_env_workers.keys()):
            child = self._drop_local_env_session(session, env_key)
            if child is not None:
                child_sessions.append(child)
        flushed = False
        for child in child_sessions:
            if child.pending_rollout and self.agent is not None and not self._is_stale_launch(child):
                self._flush_session_rollout(child)
                flushed = True
            self.telemetry.remove_worker(child.worker_id)
        if session.pending_rollout and self.agent is not None and not self._is_stale_launch(session):
            self._flush_session_rollout(session)
            flushed = True
        if flushed:
            await self._maybe_update(force=True)
        self.telemetry.remove_worker(session.worker_id)
        self.sessions.pop(session.worker_id, None)
        await self.broadcast_dashboard(force=True)

    async def on_client_reset(self, session: WorkerSession, reason: str) -> None:
        if self._is_stale_launch(session):
            return
        clean_reason = reason.strip()[:64] if isinstance(reason, str) and reason.strip() else "client_reset"
        if session.pending_rollout:
            self._flush_session_rollout(session)
        if session.episode_step > 0:
            session.best_return = max(session.best_return, session.episode_return)
            self._record_episode(session, clean_reason)
        self._reset_session_episode(session, clean_reason)
        await self._maybe_update()
        await self.broadcast_dashboard(force=True)

    async def on_worker_hello(self, session: WorkerSession, payload: Dict[str, Any]) -> Dict[str, Any]:
        validate_hello(payload)
        session.config = self._normalized_config(payload.get("config", {}))
        session.track = payload.get("track", {}) if isinstance(payload.get("track"), dict) else {}
        session.sensor_config = payload.get("sensorConfig", {}) if isinstance(payload.get("sensorConfig"), dict) else {}
        session.requested_time_scale = session.config.get("timeScale", 1.0)
        session.applied_time_scale = session.config.get("timeScale", 1.0)
        self._maybe_reset_for_new_launch(session)
        state = payload.get("state", {})
        vision_observation = payload.get("visionObservation") if isinstance(payload.get("visionObservation"), dict) else None
        observation = self._raw_observation(session, state, vision_observation)
        self._assert_compatible_run(session.config, session.track, session.sensor_config, len(observation))
        session.environment_fingerprint = self.environment_fingerprint
        self.config = dict(session.config)
        self.track = dict(session.track)
        self.sensor_config = dict(session.sensor_config)
        if self.experiment is None:
            self._start_experiment(session)
        _trainer_log(
            "worker_hello",
            worker_id=session.worker_id,
            launch_key=session.config.get("launchKey"),
            track_id=session.config.get("trackId"),
            track_name=session.config.get("trackName"),
            worker_count=session.config.get("workerCount"),
            checkpoint_mode=session.config.get("checkpointMode"),
            progress_mode=session.config.get("progressMode"),
            observation_mode=session.config.get("observationMode"),
            observation_encoder=session.config.get("visionEncoder") if session.config.get("observationMode") in {"vision", "hybrid"} else "state-mlp",
            session_id=payload.get("sessionId"),
        )
        await self.broadcast_dashboard(force=True)
        return {
            "type": "hello",
            "protocol": PROTOCOL_VERSION,
            "trainer": "ppo",
            "workerId": session.worker_id,
            "checkpointPath": str(self.checkpoint_path),
            "actionSpace": self.action_space_name,
            "dashboardUrl": self.dashboard_url,
            "rolloutSteps": self.args.rollout_steps,
            "expectedStepId": 0,
            "policyVersion": self.agent.policy_version if self.agent is not None else 0,
            "environmentFingerprint": self.environment_fingerprint,
            "observationSchema": OBSERVATION_SCHEMA_VERSION,
            "featureNames": self.feature_names,
        }

    def _advance_worker_state(
        self,
        session: WorkerSession,
        state: Dict[str, Any],
        step_id: int,
        runtime: Dict[str, Any] | None = None,
        vision_observation: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        if self.agent is None:
            raise RuntimeError("Trainer received state before hello")
        if self._is_stale_launch(session):
            return {
                "type": "control",
                "protocol": PROTOCOL_VERSION,
                "stepId": step_id,
                "controls": {"up": False, "right": False, "down": False, "left": False},
                "reset": True,
                "reason": "stale_launch",
                "policyVersion": self.agent.policy_version,
                "status": self._status_payload(session),
            }

        if isinstance(runtime, dict):
            self._update_runtime_metrics(session, {"runtime": runtime})

        observation = self._observation(session, state, vision_observation)
        session.current_state = state
        session.current_observation = observation
        session.current_time_seconds = float(state.get("timeSeconds", 0.0))
        session.checkpoint_index = int(state.get("checkpointIndex", 0) or 0)
        session.total_checkpoints = int(state.get("totalCheckpoints", 0) or 0)
        self.telemetry.observe(session.worker_id, session.episode, state, evaluation=session.evaluation)

        if session.pending_reset:
            if session.current_time_seconds < 2.0 and session.checkpoint_index == 0:
                session.pending_reset = False
                session.best_progress = float("-inf")
                session.last_progress_time = 0.0
                session.episode_started_at = monotonic()
            else:
                return {
                    "type": "control",
                    "protocol": PROTOCOL_VERSION,
                    "stepId": step_id,
                    "controls": {"up": False, "right": False, "down": False, "left": False},
                    "reset": True,
                    "reason": session.last_reset_reason,
                    "policyVersion": self.agent.policy_version,
                    "status": self._status_payload(session),
                }

        route_reference = self._route_reference(session)
        progress_update = self._observe_route_progress(session, state)
        terminal_outcome = self._terminal_outcome(session, state)

        if (
            session.previous_state is not None
            and session.previous_observation is not None
            and session.previous_action is not None
            and session.previous_log_prob is not None
            and session.previous_value is not None
        ):
            terminal_reason = terminal_outcome.reason if terminal_outcome is not None else None
            reward = step_reward(
                session.previous_state,
                state,
                apply_off_track_step_penalty=bool(session.config.get("offTrackStepPenalty", True)),
                progress_mode="trajectory" if route_reference is not None else "checkpoint",
                trajectory_reference=route_reference,
                progress_gain_override=progress_update.progress_gain,
                exploration_bonus=progress_update.exploration_bonus,
            ) + self._terminal_bonus(terminal_reason, state)
            if session.previous_collect:
                next_value = 0.0 if terminal_outcome is not None and terminal_outcome.terminated else self.agent.value_only(observation)
                session.pending_rollout.append(
                    PendingTransition(
                        observation=self.agent.pack_observation(session.previous_observation),
                        action=session.previous_action,
                        log_prob=session.previous_log_prob,
                        value=session.previous_value,
                        reward=reward,
                        next_value=next_value,
                        terminated=bool(terminal_outcome and terminal_outcome.terminated),
                        truncated=bool(terminal_outcome and terminal_outcome.truncated),
                    )
                )
            session.episode_return += reward
            session.episode_step += 1
            session.total_steps += 1
            if session.previous_collect:
                self.global_step += 1
                self.step_timestamps.append(monotonic())

        if terminal_outcome is not None:
            terminal_reason = terminal_outcome.reason
            if terminal_reason == "finished":
                session.finished_runs += 1
                self.finished_runs += 1
            session.best_return = max(session.best_return, session.episode_return)
            self._record_episode(session, terminal_reason)
            self._reset_session_episode(session, terminal_reason)
            return {
                "type": "control",
                "protocol": PROTOCOL_VERSION,
                "stepId": step_id,
                "controls": {"up": False, "right": False, "down": False, "left": False},
                "reset": True,
                "reason": terminal_reason,
                "policyVersion": self.agent.policy_version,
                "evaluation": session.evaluation,
                "status": self._status_payload(session),
            }

        action_index, log_prob, value, collect = self._select_action(session, state, observation)
        session.current_action_label = str(self.action_space[action_index]["label"])
        session.previous_state = state
        session.previous_observation = observation
        session.previous_action = action_index
        session.previous_log_prob = log_prob
        session.previous_value = value
        session.previous_collect = collect

        return {
            "type": "control",
            "protocol": PROTOCOL_VERSION,
            "stepId": step_id,
            "controls": self.action_space[action_index]["controls"],
            "reset": False,
            "policyVersion": self.agent.policy_version,
            "evaluation": session.evaluation,
            "status": self._status_payload(session),
        }

    async def on_worker_state(self, session: WorkerSession, payload: Dict[str, Any]) -> Dict[str, Any]:
        envelope = parse_step(payload)
        if envelope.step_id == session.last_step_id and session.cached_step_response is not None:
            return session.cached_step_response
        expected_step_id = session.last_step_id + 1
        if envelope.step_id != expected_step_id:
            raise ProtocolError(f"Expected state.stepId {expected_step_id}, received {envelope.step_id}")

        result = self._advance_worker_state(
            session,
            envelope.state,
            envelope.step_id,
            envelope.runtime,
            envelope.vision_observation,
        )

        extra_controls: list[Dict[str, Any]] = []
        active_env_keys: set[str] = set()
        if envelope.extra_states:
            for entry in envelope.extra_states:
                env_key = entry.get("envKey")
                env_state = entry.get("state")
                env_vision = entry.get("visionObservation") if isinstance(entry.get("visionObservation"), dict) else None
                assert isinstance(env_key, str) and isinstance(env_state, dict)
                active_env_keys.add(env_key)
                child_session = self._ensure_local_env_session(session, env_key)
                child_result = self._advance_worker_state(
                    child_session,
                    env_state,
                    envelope.step_id,
                    envelope.runtime,
                    env_vision,
                )
                child_result["workerId"] = child_session.worker_id
                child_result["envKey"] = env_key
                extra_controls.append(child_result)

        removed_child = False
        for env_key in list(session.local_env_workers.keys()):
            if env_key in active_env_keys:
                continue
            child = self._drop_local_env_session(session, env_key)
            if child is None:
                continue
            removed_child = True
            if child.pending_rollout and self.agent is not None and not self._is_stale_launch(child):
                self._flush_session_rollout(child)
            self.telemetry.remove_worker(child.worker_id)

        updated = await self._maybe_update()
        if updated:
            self._reselect_control(session, result)
            for item in extra_controls:
                child_session = self.sessions.get(item.get("workerId"))
                if child_session is not None:
                    self._reselect_control(child_session, item)
        force_dashboard = removed_child or bool(result.get("reset")) or any(bool(item.get("reset")) for item in extra_controls)
        result["status"] = self._status_payload(session)
        for item in extra_controls:
            child_session = self.sessions.get(item.get("workerId"))
            if child_session is not None:
                item["status"] = self._status_payload(child_session)
        await self.broadcast_dashboard(force=force_dashboard)
        result["extraControls"] = extra_controls
        session.last_step_id = envelope.step_id
        session.cached_step_response = result
        return result


class DashboardRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, directory: str, **kwargs: Any) -> None:
        super().__init__(*args, directory=directory, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return


def start_dashboard_server(args: argparse.Namespace) -> ThreadingHTTPServer:
    dashboard_dir = Path(__file__).resolve().parent.parent

    def handler(*handler_args: Any, **handler_kwargs: Any) -> DashboardRequestHandler:
        return DashboardRequestHandler(*handler_args, directory=str(dashboard_dir), **handler_kwargs)

    server = ThreadingHTTPServer((args.dashboard_host, args.dashboard_port), handler)
    thread = threading.Thread(target=server.serve_forever, name="polytrack-dashboard", daemon=True)
    thread.start()
    return server


async def connection_handler(websocket: Any, coordinator: TrainingCoordinator) -> None:
    session: WorkerSession | None = None
    is_dashboard = False
    try:
        async for message in websocket:
            payload = json.loads(message)
            if not isinstance(payload, dict):
                continue
            message_type = payload.get("type")
            if message_type == "dashboard_hello":
                is_dashboard = True
                await coordinator.register_dashboard(websocket)
            elif message_type == "hello":
                if session is None:
                    session = coordinator.create_session()
                try:
                    await websocket.send(json.dumps(await coordinator.on_worker_hello(session, payload)))
                except ValueError as error:
                    _trainer_log("worker_hello_error", worker_id=session.worker_id, error=str(error))
                    await websocket.send(json.dumps({"type": "error", "message": str(error)}))
            elif message_type == "state":
                if session is None:
                    await websocket.send(json.dumps({"type": "error", "message": "State received before hello"}))
                    continue
                try:
                    await websocket.send(json.dumps(await coordinator.on_worker_state(session, payload)))
                except ValueError as error:
                    _trainer_log("worker_state_error", worker_id=session.worker_id, error=str(error))
                    await websocket.send(json.dumps({"type": "error", "message": str(error)}))
            elif message_type == "event":
                event_name = payload.get("event")
                if event_name == "browser_debug":
                    entry = payload.get("payload", {})
                    if isinstance(entry, dict):
                        _trainer_log(
                            "browser_debug",
                            worker_id=session.worker_id if session is not None else None,
                            browser_event=entry.get("event"),
                            at=entry.get("at"),
                            href=entry.get("href"),
                            payload=entry.get("payload"),
                        )
                    else:
                        _trainer_log("browser_debug", worker_id=session.worker_id if session is not None else None, payload=entry)
                elif event_name == "client_reset":
                    _trainer_log(
                        "client_reset",
                        worker_id=session.worker_id if session is not None else None,
                        reason=payload.get("reason"),
                    )
                    if session is not None:
                        await coordinator.on_client_reset(session, str(payload.get("reason") or "client_reset"))
                else:
                    _trainer_log(
                        "client_event",
                        worker_id=session.worker_id if session is not None else None,
                        event=event_name,
                        payload=payload,
                    )
                continue
            else:
                await websocket.send(json.dumps({"type": "error", "message": f"Unknown message type: {message_type}"}))
    finally:
        if is_dashboard:
            coordinator.unregister_dashboard(websocket)
        if session is not None:
            await coordinator.unregister_worker(session)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PolyTrack shared PPO trainer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dashboard-host", default="127.0.0.1")
    parser.add_argument("--dashboard-port", type=int, default=8766)
    parser.add_argument("--dashboard-interval", type=float, default=0.2)
    parser.add_argument("--history-size", type=int, default=240)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--checkpoint-dir", default="training/checkpoints")
    parser.add_argument("--run-dir", default="training/runs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--heatmap-size", type=int, default=56)
    return parser


async def serve(args: argparse.Namespace) -> None:
    coordinator = TrainingCoordinator(args)
    dashboard_server = start_dashboard_server(args)
    try:
        async with websockets.serve(lambda ws: connection_handler(ws, coordinator), args.host, args.port, max_size=2**22):
            print(f"PolyTrack trainer listening on ws://{_safe_host(args.host)}:{args.port}")
            print(f"PolyTrack dashboard available at {coordinator.dashboard_url}")
            await asyncio.Future()
    finally:
        dashboard_server.shutdown()
        dashboard_server.server_close()


def main() -> None:
    args = build_parser().parse_args()
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        print("PolyTrack trainer stopped")
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            message = (
                f"Training server could not start because port {args.port} or dashboard port {args.dashboard_port} "
                "is already in use. Stop the old trainer first, or run with different --port/--dashboard-port values."
            )
            raise SystemExit(message) from None
        raise


if __name__ == "__main__":
    main()
