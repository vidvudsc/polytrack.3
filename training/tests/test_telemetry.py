from __future__ import annotations

import unittest

from training.telemetry import SpatialTelemetry
from training.tests.common import sample_state, sample_track


class TelemetryTests(unittest.TestCase):
    def test_snapshot_contains_heatmap_live_and_ranked_lines(self) -> None:
        telemetry = SpatialTelemetry(grid_size=12)
        for index in range(8):
            telemetry.observe("car-01", 1, sample_state(index * 50, index * 0.05, x=index, z=index * 2))
        snapshot = telemetry.snapshot(sample_track(), "car-01")
        self.assertEqual(snapshot["heatmap"]["size"], 12)
        self.assertGreater(sum(snapshot["heatmap"]["cells"]), 0)
        self.assertTrue(snapshot["liveTrajectories"][0]["isBest"])
        telemetry.complete_episode("car-01", 1, 12.5, 450.0, False, None, "timeout")
        completed = telemetry.snapshot(sample_track(), "car-01")
        self.assertEqual(completed["bestLines"][0]["episodeReturn"], 12.5)

    def test_successful_checkpoint_leg_becomes_a_full_3d_reference(self) -> None:
        telemetry = SpatialTelemetry()
        for index, (checkpoint, x, y, z) in enumerate(
            [(0, 0.0, 1.0, 0.0), (0, 8.0, 5.0, -6.0), (0, 16.0, 9.0, -12.0), (1, 20.0, 10.0, -10.0)]
        ):
            state = sample_state(index * 100, index * 0.2, started=True, x=x, z=z)
            state["position"]["y"] = y
            state["checkpointIndex"] = checkpoint
            telemetry.observe("car-01", 1, state)

        reference = telemetry.completed_leg_reference("car-01", 0)
        self.assertIsNotNone(reference)
        self.assertEqual(reference["source"], "learned-checkpoint-leg")
        self.assertEqual(reference["points"][-1]["y"], 10.0)
        self.assertGreater(reference["points"][-1]["progress"], 0.0)

    def test_fastest_finish_is_used_as_the_full_route(self) -> None:
        telemetry = SpatialTelemetry()
        for episode, lap_time, y in [(1, 12.0, 3.0), (2, 9.0, 7.0)]:
            for index in range(3):
                state = sample_state(index * 100, index * lap_time / 2.0, started=True, x=index * 5.0, z=index * 8.0)
                state["position"]["y"] = y + index
                telemetry.observe("car-01", episode, state)
            telemetry.complete_episode("car-01", episode, 100.0, 500.0, True, lap_time, "finished")

        reference = telemetry.best_finished_reference()
        self.assertIsNotNone(reference)
        self.assertEqual(reference["lapTime"], 9.0)
        self.assertEqual(reference["points"][0]["y"], 7.0)


if __name__ == "__main__":
    unittest.main()
