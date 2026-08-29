from __future__ import annotations

import unittest

import torch

from training.tests.common import sample_vision_observation
from training.vision import VisionObservationError, decode_vision_observation, vision_pixel_count


class VisionTests(unittest.TestCase):
    def test_browser_frame_decodes_and_resizes(self) -> None:
        observation = sample_vision_observation(80, 60)
        pixels = decode_vision_observation(observation, width=40, height=24)
        self.assertIsInstance(pixels, torch.Tensor)
        self.assertEqual(pixels.dtype, torch.float32)
        self.assertTrue(pixels.is_contiguous())
        self.assertEqual(len(pixels), vision_pixel_count(40, 24))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in pixels))

    def test_missing_or_invalid_frames_fail_fast(self) -> None:
        with self.assertRaises(VisionObservationError):
            decode_vision_observation(None)
        with self.assertRaises(VisionObservationError):
            decode_vision_observation({"dataUrl": "data:image/jpeg;base64,not-base64"})


if __name__ == "__main__":
    unittest.main()
