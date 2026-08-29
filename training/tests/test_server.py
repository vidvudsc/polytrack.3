from __future__ import annotations

import asyncio
import tempfile
import unittest

from training.protocol import PROTOCOL_VERSION, ProtocolError
from training.server import PendingTransition, TrainingCoordinator, build_parser
from training.tests.common import sample_state, sample_track, sample_vision_observation


class ServerTests(unittest.TestCase):
    def coordinator(self, directory: str) -> TrainingCoordinator:
        args = build_parser().parse_args(
            [
                "--checkpoint-dir",
                f"{directory}/checkpoints",
                "--run-dir",
                f"{directory}/runs",
                "--rollout-steps",
                "100",
                "--hidden-size",
                "16",
                "--train-epochs",
                "1",
            ]
        )
        return TrainingCoordinator(args)

    def test_truncation_bootstraps_but_termination_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            coordinator = self.coordinator(directory)
            coordinator.environment_fingerprint = "test"
            coordinator._build_agent(3)
            session = coordinator.create_session()
            session.pending_rollout.append(PendingTransition([0.0, 0.0, 0.0], 0, -0.2, 10.0, 1.0, 20.0, False, True))
            coordinator._flush_session_rollout(session)
            truncated_return = coordinator.agent.buffer.returns[-1]
            coordinator.agent.buffer.clear()
            session.pending_rollout.append(PendingTransition([0.0, 0.0, 0.0], 0, -0.2, 10.0, 1.0, 20.0, True, False))
            coordinator._flush_session_rollout(session)
            terminated_return = coordinator.agent.buffer.returns[-1]
            self.assertAlmostEqual(truncated_return, 1.0 + coordinator.agent.gamma * 20.0, places=6)
            self.assertAlmostEqual(terminated_return, 1.0, places=6)

    def test_lockstep_replays_duplicate_and_rejects_gap(self) -> None:
        async def exercise() -> None:
            with tempfile.TemporaryDirectory() as directory:
                coordinator = self.coordinator(directory)
                session = coordinator.create_session()
                state = sample_state()
                await coordinator.on_worker_hello(
                    session,
                    {
                        "type": "hello",
                        "protocol": PROTOCOL_VERSION,
                        "config": {"launchKey": "test", "checkpointMode": "fresh", "trackId": "test-track"},
                        "sensorConfig": {"sensorAnglesDegrees": list(range(9))},
                        "track": sample_track(),
                        "state": state,
                    },
                )
                message = {"type": "state", "protocol": PROTOCOL_VERSION, "stepId": 0, "state": state}
                response = await coordinator.on_worker_state(session, message)
                duplicate = await coordinator.on_worker_state(session, message)
                self.assertIs(response, duplicate)
                with self.assertRaises(ProtocolError):
                    await coordinator.on_worker_state(
                        session,
                        {"type": "state", "protocol": PROTOCOL_VERSION, "stepId": 2, "state": sample_state(frame=100)},
                    )

        asyncio.run(exercise())

    def test_visual_hello_builds_scratch_cnn_and_accepts_frames(self) -> None:
        async def exercise() -> None:
            with tempfile.TemporaryDirectory() as directory:
                coordinator = self.coordinator(directory)
                session = coordinator.create_session()
                state = sample_state()
                vision = sample_vision_observation(64, 48)
                response = await coordinator.on_worker_hello(
                    session,
                    {
                        "type": "hello",
                        "protocol": PROTOCOL_VERSION,
                        "config": {
                            "launchKey": "vision-test",
                            "checkpointMode": "fresh",
                            "trackId": "test-track",
                            "observationMode": "vision",
                            "visionWidth": 64,
                            "visionHeight": 48,
                            "visionMemoryFrames": 2,
                        },
                        "sensorConfig": {"sensorAnglesDegrees": list(range(9))},
                        "track": sample_track(),
                        "state": state,
                        "visionObservation": vision,
                    },
                )
                self.assertEqual(coordinator.agent.encoder_type, "cnn")
                self.assertEqual(coordinator.normalizer.passthrough_prefix, 64 * 48 * 3 * 2)
                self.assertEqual(response["featureNames"], ["pixels[2x48x64xRGB]"])
                control = await coordinator.on_worker_state(
                    session,
                    {
                        "type": "state",
                        "protocol": PROTOCOL_VERSION,
                        "stepId": 0,
                        "state": sample_state(frame=100, time_seconds=0.1),
                        "visionObservation": vision,
                    },
                )
                self.assertEqual(control["type"], "control")
                self.assertEqual(len(session.vision_frame_history), 2)

        asyncio.run(exercise())

    def test_checkpoint_success_teaches_the_route_to_other_workers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            coordinator = self.coordinator(directory)
            teacher = coordinator.create_session()
            for index, (checkpoint, x, y, z) in enumerate(
                [(0, 0.0, 1.0, 0.0), (0, 8.0, 4.0, -8.0), (0, 16.0, 8.0, -16.0), (1, 20.0, 9.0, -12.0)]
            ):
                state = sample_state(index * 100, index * 0.2, started=True, x=x, z=z)
                state["position"]["y"] = y
                state["checkpointIndex"] = checkpoint
                state["distanceToCurrentCheckpoint"] = 30.0 - index
                coordinator.telemetry.observe(teacher.worker_id, teacher.episode, state)
                teacher.checkpoint_index = checkpoint
                coordinator._observe_route_progress(teacher, state)

            self.assertIn("0", coordinator.learned_leg_references)
            learner = coordinator.create_session()
            learner.checkpoint_index = 0
            reference = coordinator._route_reference(learner)
            self.assertIs(reference, coordinator.learned_leg_references["0"])
            self.assertEqual(reference["source"], "learned-checkpoint-leg")
            spatial = coordinator._spatial_snapshot(learner.worker_id)
            self.assertEqual(spatial["routeGuidance"][0]["source"], "learned-checkpoint-leg")


if __name__ == "__main__":
    unittest.main()
