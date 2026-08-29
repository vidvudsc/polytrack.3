from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict


def _point_from_state(state: Dict[str, Any]) -> Dict[str, float] | None:
    position = state.get("position")
    if not isinstance(position, dict):
        return None
    try:
        x = float(position.get("x", 0.0))
        y = float(position.get("y", 0.0))
        z = float(position.get("z", 0.0))
        frame = float(state.get("frame", 0.0))
        time_seconds = float(state.get("timeSeconds", 0.0))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x, y, z, frame, time_seconds)):
        return None
    return {
        "x": x,
        "y": y,
        "z": z,
        "frame": frame,
        "timeSeconds": time_seconds,
        "checkpoint": float(state.get("checkpointIndex", 0.0) or 0.0),
    }


def _downsample(points: list[Dict[str, float]], limit: int) -> list[Dict[str, float]]:
    if len(points) <= limit:
        return points
    stride = max(math.ceil(len(points) / limit), 1)
    sampled = points[::stride]
    if sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    return sampled[:limit]


def _reference_from_points(points: list[Dict[str, float]], **metadata: Any) -> Dict[str, Any] | None:
    reference_points: list[Dict[str, float]] = []
    cumulative = 0.0
    previous: Dict[str, float] | None = None
    for point in points:
        current = {
            "x": float(point.get("x", 0.0)),
            "y": float(point.get("y", 0.0)),
            "z": float(point.get("z", 0.0)),
        }
        if previous is not None:
            cumulative += math.dist(
                (current["x"], current["y"], current["z"]),
                (previous["x"], previous["y"], previous["z"]),
            )
        reference_points.append({**current, "progress": cumulative})
        previous = current
    if len(reference_points) < 2 or cumulative <= 1e-6:
        return None
    return {**metadata, "length": cumulative, "points": reference_points}


@dataclass
class SpatialTelemetry:
    history_points: int = 50_000
    live_points: int = 2_000
    completed_lines: int = 24
    grid_size: int = 56
    occupancy: Deque[tuple[float, float]] = field(init=False)
    live: Dict[str, Deque[Dict[str, float]]] = field(default_factory=dict)
    completed: list[Dict[str, Any]] = field(default_factory=list)
    worker_episode: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.occupancy = deque(maxlen=self.history_points)

    def reset(self) -> None:
        self.occupancy.clear()
        self.live.clear()
        self.completed.clear()
        self.worker_episode.clear()

    def observe(self, worker_id: str, episode: int, state: Dict[str, Any], evaluation: bool = False) -> None:
        point = _point_from_state(state)
        if point is None:
            return
        previous_episode = self.worker_episode.get(worker_id)
        if previous_episode is not None and previous_episode != episode:
            self.live[worker_id] = deque(maxlen=self.live_points)
        self.worker_episode[worker_id] = episode
        line = self.live.setdefault(worker_id, deque(maxlen=self.live_points))
        if line:
            previous = line[-1]
            distance = math.sqrt(
                (point["x"] - previous["x"]) ** 2
                + (point["y"] - previous["y"]) ** 2
                + (point["z"] - previous["z"]) ** 2
            )
            frame_delta = point["frame"] - previous["frame"]
            if distance < 0.35 and frame_delta < 100:
                return
        point["evaluation"] = 1.0 if evaluation else 0.0
        line.append(point)
        self.occupancy.append((point["x"], point["z"]))

    def complete_episode(
        self,
        worker_id: str,
        episode: int,
        episode_return: float,
        progress: float,
        finished: bool,
        lap_time: float | None,
        reason: str,
        evaluation: bool = False,
    ) -> None:
        line = list(self.live.get(worker_id, []))
        if len(line) >= 2:
            self.completed.append(
                {
                    "workerId": worker_id,
                    "episode": episode,
                    "episodeReturn": float(episode_return),
                    "progress": float(progress),
                    "finished": bool(finished),
                    "lapTime": float(lap_time) if lap_time is not None else None,
                    "reason": reason,
                    "evaluation": bool(evaluation),
                    "points": _downsample(line, 800),
                }
            )
            self.completed.sort(
                key=lambda item: (
                    1 if item["finished"] else 0,
                    item["progress"],
                    item["episodeReturn"],
                    -item["lapTime"] if item["lapTime"] is not None else float("-inf"),
                ),
                reverse=True,
            )
            del self.completed[self.completed_lines :]
        self.live[worker_id] = deque(maxlen=self.live_points)
        self.worker_episode[worker_id] = episode + 1

    def remove_worker(self, worker_id: str) -> None:
        self.live.pop(worker_id, None)
        self.worker_episode.pop(worker_id, None)

    def best_finished_reference(self) -> Dict[str, Any] | None:
        finished = [line for line in self.completed if bool(line.get("finished")) and len(line.get("points", [])) >= 2]
        if not finished:
            return None
        best = min(
            finished,
            key=lambda line: float(line["lapTime"]) if isinstance(line.get("lapTime"), (int, float)) else float("inf"),
        )
        return _reference_from_points(
            [point for point in best["points"] if isinstance(point, dict)],
            source="learned-finished-drive",
            workerId=best.get("workerId"),
            episode=best.get("episode"),
            lapTime=best.get("lapTime"),
        )

    def completed_leg_reference(self, worker_id: str, checkpoint_index: int) -> Dict[str, Any] | None:
        """Build a route from a live drive after it reaches the next checkpoint."""

        line = list(self.live.get(worker_id, []))
        leg = [point for point in line if int(point.get("checkpoint", -1)) == checkpoint_index]
        next_point = next(
            (point for point in line if int(point.get("checkpoint", -1)) > checkpoint_index),
            None,
        )
        if next_point is not None:
            leg.append(next_point)
        leg = _downsample(leg, 400)
        if len(leg) < 2:
            return None
        duration = max(float(leg[-1]["timeSeconds"]) - float(leg[0]["timeSeconds"]), 0.0)
        return _reference_from_points(
            leg,
            source="learned-checkpoint-leg",
            workerId=worker_id,
            checkpointIndex=checkpoint_index,
            duration=duration,
        )

    def _all_map_points(self, track: Dict[str, Any]) -> list[tuple[float, float]]:
        points = list(self.occupancy)
        bounds_parts = track.get("boundsParts") if isinstance(track.get("boundsParts"), dict) else None
        if bounds_parts is not None:
            for edge_name in ("min", "max"):
                edge = bounds_parts.get(edge_name)
                if isinstance(edge, dict):
                    points.append((float(edge.get("x", 0.0)), float(edge.get("z", 0.0))))
        start = track.get("start") if isinstance(track.get("start"), dict) else None
        start_position = start.get("position") if isinstance(start, dict) and isinstance(start.get("position"), dict) else None
        if start_position is not None:
            points.append((float(start_position.get("x", 0.0)), float(start_position.get("z", 0.0))))
        for collection_name in ("checkpoints", "finishDetectors"):
            collection = track.get(collection_name)
            if not isinstance(collection, list):
                continue
            for detector in collection:
                center = detector.get("center") if isinstance(detector, dict) else None
                if isinstance(center, dict):
                    points.append((float(center.get("x", 0.0)), float(center.get("z", 0.0))))
        return points

    def _bounds(self, track: Dict[str, Any]) -> Dict[str, float]:
        points = self._all_map_points(track)
        if not points:
            return {"minX": -50.0, "maxX": 50.0, "minZ": -50.0, "maxZ": 50.0}
        min_x = min(point[0] for point in points)
        max_x = max(point[0] for point in points)
        min_z = min(point[1] for point in points)
        max_z = max(point[1] for point in points)
        span = max(max_x - min_x, max_z - min_z, 20.0)
        padding = span * 0.08
        return {
            "minX": min_x - padding,
            "maxX": max_x + padding,
            "minZ": min_z - padding,
            "maxZ": max_z + padding,
        }

    def _heatmap(self, bounds: Dict[str, float]) -> Dict[str, Any]:
        size = self.grid_size
        cells = [0] * (size * size)
        span_x = max(bounds["maxX"] - bounds["minX"], 1e-6)
        span_z = max(bounds["maxZ"] - bounds["minZ"], 1e-6)
        for x, z in self.occupancy:
            column = min(max(int((x - bounds["minX"]) / span_x * size), 0), size - 1)
            row = min(max(int((z - bounds["minZ"]) / span_z * size), 0), size - 1)
            cells[row * size + column] += 1
        return {"size": size, "cells": cells, "max": max(cells, default=0)}

    def snapshot(self, track: Dict[str, Any], best_worker_id: str | None = None) -> Dict[str, Any]:
        bounds = self._bounds(track)
        live_lines = []
        for worker_id, points in sorted(self.live.items()):
            if not points:
                continue
            live_lines.append(
                {
                    "workerId": worker_id,
                    "isBest": worker_id == best_worker_id,
                    "points": _downsample(list(points), 360),
                }
            )
        return {
            "bounds": bounds,
            "track": {
                "start": track.get("start"),
                "checkpoints": track.get("checkpoints", []),
                "finishDetectors": track.get("finishDetectors", []),
                "boundsParts": track.get("boundsParts"),
            },
            "liveTrajectories": live_lines,
            "bestLines": self.completed[:6],
            "heatmap": self._heatmap(bounds),
        }
