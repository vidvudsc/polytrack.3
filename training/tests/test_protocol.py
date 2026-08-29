from __future__ import annotations

import unittest

from training.features import OBSERVATION_SCHEMA_VERSION
from training.protocol import PROTOCOL_VERSION, ProtocolError, environment_fingerprint, parse_step, validate_hello
from training.tests.common import sample_state, sample_track, sample_vision_observation


class ProtocolTests(unittest.TestCase):
    def test_hello_and_step_require_protocol_v2(self) -> None:
        payload = {"type": "hello", "protocol": PROTOCOL_VERSION, "config": {}, "state": sample_state()}
        validate_hello(payload)
        with self.assertRaises(ProtocolError):
            validate_hello({**payload, "protocol": "legacy"})
        with self.assertRaises(ProtocolError):
            parse_step({"type": "state", "protocol": "legacy", "stepId": 0, "state": sample_state()})

    def test_step_id_and_state_are_validated(self) -> None:
        envelope = parse_step(
            {"type": "state", "protocol": PROTOCOL_VERSION, "stepId": 4, "state": sample_state(), "extraStates": []}
        )
        self.assertEqual(envelope.step_id, 4)
        with self.assertRaises(ProtocolError):
            parse_step({"type": "state", "protocol": PROTOCOL_VERSION, "stepId": -1, "state": sample_state()})

    def test_visual_mode_requires_real_browser_frames(self) -> None:
        payload = {
            "type": "hello",
            "protocol": PROTOCOL_VERSION,
            "config": {"observationMode": "vision"},
            "state": sample_state(),
        }
        with self.assertRaises(ProtocolError):
            validate_hello(payload)
        vision = sample_vision_observation()
        validate_hello({**payload, "visionObservation": vision})
        envelope = parse_step(
            {
                "type": "state",
                "protocol": PROTOCOL_VERSION,
                "stepId": 0,
                "state": sample_state(),
                "visionObservation": vision,
            }
        )
        self.assertEqual(envelope.vision_observation, vision)

    def test_fingerprint_changes_with_physics_and_track_geometry(self) -> None:
        config = {"actionSpace": "bucket9", "physicsVersion": "a", "decisionFrames": 50}
        track = sample_track()
        sensor_config = {"sensorAnglesDegrees": [-30, 0, 30]}
        first = environment_fingerprint(config, track, sensor_config, OBSERVATION_SCHEMA_VERSION)
        second = environment_fingerprint({**config, "physicsVersion": "b"}, track, sensor_config, OBSERVATION_SCHEMA_VERSION)
        moved_track = sample_track()
        moved_track["checkpoints"][0]["center"]["x"] = 99.0
        third = environment_fingerprint(config, moved_track, sensor_config, OBSERVATION_SCHEMA_VERSION)
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, third)

    def test_visual_fingerprint_changes_with_camera_shape(self) -> None:
        config = {
            "actionSpace": "bucket9",
            "physicsVersion": "a",
            "decisionFrames": 100,
            "observationMode": "vision",
            "visionWidth": 160,
            "visionHeight": 96,
            "visionMemoryFrames": 2,
        }
        first = environment_fingerprint(config, sample_track(), {}, OBSERVATION_SCHEMA_VERSION)
        second = environment_fingerprint({**config, "visionWidth": 192}, sample_track(), {}, OBSERVATION_SCHEMA_VERSION)
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
