from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict

from .features import trajectory_progress


@dataclass(frozen=True)
class RouteProgressUpdate:
    progress_gain: float = 0.0
    exploration_bonus: float = 0.0
    score: float = 0.0
    meaningful_progress: bool = False
    source: str = "checkpoint-exploration"


def _position(state: Dict[str, Any]) -> tuple[float, float, float] | None:
    value = state.get("position")
    if not isinstance(value, dict):
        return None
    try:
        point = (float(value.get("x", 0.0)), float(value.get("y", 0.0)), float(value.get("z", 0.0)))
    except (TypeError, ValueError):
        return None
    return point if all(math.isfinite(component) for component in point) else None


def _target_distance(state: Dict[str, Any]) -> float | None:
    for key in ("distanceToCurrentCheckpoint", "distanceToFinish"):
        value = state.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return max(float(value), 0.0)
    return None


def _reference_token(reference: Dict[str, Any] | None) -> tuple[int, int, float] | None:
    if not isinstance(reference, dict) or not isinstance(reference.get("points"), list):
        return None
    points = reference["points"]
    last_progress = float(points[-1].get("progress", 0.0)) if points and isinstance(points[-1], dict) else 0.0
    return id(reference), len(points), last_progress


@dataclass
class RouteProgressTracker:
    """Stateful shaping that stays useful when the correct route moves away from its next gate."""

    checkpoint_index: int = -1
    best_target_distance: float | None = None
    leg_distance_improvement: float = 0.0
    best_reference_progress: float | None = None
    reference_segment: int | None = None
    reference_token: tuple[int, int, float] | None = None
    last_position: tuple[float, float, float] | None = None
    visited_cells: set[tuple[int, int, int]] = field(default_factory=set)

    def reset(self) -> None:
        self.checkpoint_index = -1
        self.best_target_distance = None
        self.leg_distance_improvement = 0.0
        self.best_reference_progress = None
        self.reference_segment = None
        self.reference_token = None
        self.last_position = None
        self.visited_cells.clear()

    def _exploration(self, state: Dict[str, Any], point: tuple[float, float, float] | None) -> tuple[float, bool]:
        if point is None:
            return 0.0, False
        cell = (math.floor(point[0] / 8.0), math.floor(point[1] / 4.0), math.floor(point[2] / 8.0))
        movement = 0.0 if self.last_position is None else math.dist(point, self.last_position)
        self.last_position = point
        if cell in self.visited_cells:
            return 0.0, False
        self.visited_cells.add(cell)
        if len(self.visited_cells) == 1 or movement < 0.75 or not bool(state.get("started")):
            return 0.0, False
        # New space gets a visible learning signal while remaining far less
        # valuable than real route progress or a checkpoint. Repeated circles
        # stop paying as soon as their cells have been visited once.
        return 0.05, True

    def observe(
        self,
        state: Dict[str, Any],
        trajectory_reference: Dict[str, Any] | None = None,
    ) -> RouteProgressUpdate:
        checkpoint_index = max(int(state.get("checkpointIndex", 0) or 0), 0)
        checkpoint_advanced = self.checkpoint_index >= 0 and checkpoint_index > self.checkpoint_index
        if checkpoint_index != self.checkpoint_index:
            self.checkpoint_index = checkpoint_index
            self.best_target_distance = _target_distance(state)
            self.leg_distance_improvement = 0.0
            self.visited_cells.clear()
            self.last_position = None

        point = _position(state)
        exploration_bonus, explored_new_cell = self._exploration(state, point)
        token = _reference_token(trajectory_reference)

        if token is not None:
            info = trajectory_progress(
                state,
                trajectory_reference,
                segment_hint=self.reference_segment,
            )
            if info is not None:
                current_progress = float(info["progress"])
                if token != self.reference_token or self.best_reference_progress is None:
                    self.reference_token = token
                    self.best_reference_progress = current_progress
                    self.reference_segment = int(info["segmentIndex"])
                    progress_gain = 0.0
                else:
                    progress_gain = max(current_progress - self.best_reference_progress, 0.0)
                    if current_progress >= self.best_reference_progress - 1.0:
                        self.reference_segment = int(info["segmentIndex"])
                    self.best_reference_progress = max(self.best_reference_progress, current_progress)
                score = checkpoint_index * 1000.0 + float(self.best_reference_progress or 0.0)
                reference_source = trajectory_reference.get("source")
                if reference_source == "learned-checkpoint-leg":
                    source = "learned-checkpoint-leg"
                elif reference_source == "learned-finished-drive":
                    source = "learned-3d-route"
                else:
                    source = "configured-3d-route"
                return RouteProgressUpdate(
                    progress_gain=progress_gain,
                    exploration_bonus=exploration_bonus,
                    score=score,
                    meaningful_progress=checkpoint_advanced or progress_gain > 0.25 or explored_new_cell,
                    source=source,
                )

        distance = _target_distance(state)
        progress_gain = 0.0
        if distance is not None:
            if self.best_target_distance is None:
                self.best_target_distance = distance
            elif distance < self.best_target_distance:
                progress_gain = self.best_target_distance - distance
                self.best_target_distance = distance
                self.leg_distance_improvement += progress_gain
        score = checkpoint_index * 1000.0 + self.leg_distance_improvement + min(len(self.visited_cells), 500) * 0.01
        return RouteProgressUpdate(
            progress_gain=progress_gain,
            exploration_bonus=exploration_bonus,
            score=score,
            meaningful_progress=checkpoint_advanced or progress_gain > 0.25 or explored_new_cell,
            source="checkpoint-exploration",
        )
