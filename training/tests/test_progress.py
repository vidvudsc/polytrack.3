from __future__ import annotations

import unittest

from training.features import trajectory_progress
from training.progress import RouteProgressTracker


def route_state(
    *,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    distance: float = 10.0,
    checkpoint: int = 0,
) -> dict:
    return {
        "started": True,
        "checkpointIndex": checkpoint,
        "distanceToCurrentCheckpoint": distance,
        "position": {"x": x, "y": y, "z": z},
        "forward": {"x": 0.0, "y": 1.0, "z": 0.0},
    }


class RouteProgressTests(unittest.TestCase):
    def test_target_distance_cannot_be_farmed_by_oscillating(self) -> None:
        tracker = RouteProgressTracker()
        tracker.observe(route_state(distance=10.0))
        detour = tracker.observe(route_state(x=9.0, distance=15.0))
        repeated_start = tracker.observe(route_state(distance=10.0))
        closer = tracker.observe(route_state(x=18.0, distance=5.0))

        self.assertEqual(detour.progress_gain, 0.0)
        self.assertGreater(detour.exploration_bonus, 0.0)
        self.assertTrue(detour.meaningful_progress)
        self.assertEqual(repeated_start.progress_gain, 0.0)
        self.assertEqual(repeated_start.exploration_bonus, 0.0)
        self.assertEqual(closer.progress_gain, 5.0)

    def test_trajectory_projection_uses_vertical_geometry(self) -> None:
        reference = {
            "points": [
                {"x": 0.0, "y": 0.0, "z": 0.0, "progress": 0.0},
                {"x": 0.0, "y": 10.0, "z": 0.0, "progress": 10.0},
                {"x": 0.0, "y": 20.0, "z": 0.0, "progress": 20.0},
            ]
        }
        info = trajectory_progress(route_state(y=15.0), reference)
        self.assertIsNotNone(info)
        self.assertAlmostEqual(info["progress"], 15.0, places=6)
        self.assertAlmostEqual(info["distance"], 0.0, places=6)

    def test_learned_route_rewards_forward_progress_once(self) -> None:
        reference = {
            "source": "learned-checkpoint-leg",
            "points": [
                {"x": 0.0, "y": 0.0, "z": 0.0, "progress": 0.0},
                {"x": 0.0, "y": 0.0, "z": 20.0, "progress": 20.0},
            ],
        }
        tracker = RouteProgressTracker()
        tracker.observe(route_state(z=0.0), reference)
        forward = tracker.observe(route_state(z=8.0), reference)
        backward = tracker.observe(route_state(z=2.0), reference)
        replay = tracker.observe(route_state(z=8.0), reference)

        self.assertAlmostEqual(forward.progress_gain, 8.0, places=6)
        self.assertEqual(forward.source, "learned-checkpoint-leg")
        self.assertEqual(backward.progress_gain, 0.0)
        self.assertEqual(replay.progress_gain, 0.0)


if __name__ == "__main__":
    unittest.main()
