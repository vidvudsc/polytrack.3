from __future__ import annotations

import unittest

import torch

from training.normalization import RunningNormalizer


class NormalizationTests(unittest.TestCase):
    def test_round_trip_preserves_statistics(self) -> None:
        normalizer = RunningNormalizer(2)
        normalizer.update([1.0, 3.0])
        normalizer.update([3.0, 7.0])
        restored = RunningNormalizer(2)
        restored.load_state_dict(normalizer.state_dict())
        self.assertEqual(restored.count, 2)
        self.assertEqual(restored.normalize([2.0, 5.0]), normalizer.normalize([2.0, 5.0]))

    def test_dimension_mismatch_is_rejected(self) -> None:
        normalizer = RunningNormalizer(3)
        with self.assertRaises(ValueError):
            normalizer.update([1.0, 2.0])

    def test_passthrough_prefix_keeps_pixels_unchanged(self) -> None:
        normalizer = RunningNormalizer(4, passthrough_prefix=3)
        normalizer.update([0.1, 0.2, 0.3, 1.0])
        normalizer.update([0.9, 0.8, 0.7, 3.0])
        normalized = normalizer.normalize([0.25, 0.5, 0.75, 2.0])
        self.assertEqual(normalized[:3], [0.25, 0.5, 0.75])
        self.assertAlmostEqual(normalized[3], 0.0, places=6)
        restored = RunningNormalizer(4, passthrough_prefix=3)
        restored.load_state_dict(normalizer.state_dict())
        self.assertEqual(restored.normalize([0.25, 0.5, 0.75, 2.0]), normalized)

    def test_tensor_input_stays_tensor(self) -> None:
        normalizer = RunningNormalizer(4, passthrough_prefix=3)
        first = torch.tensor([0.1, 0.2, 0.3, 1.0])
        second = torch.tensor([0.9, 0.8, 0.7, 3.0])
        normalizer.update(first)
        normalizer.update(second)
        normalized = normalizer.normalize(torch.tensor([0.25, 0.5, 0.75, 2.0]))
        self.assertIsInstance(normalized, torch.Tensor)
        torch.testing.assert_close(normalized[:3], torch.tensor([0.25, 0.5, 0.75]))
        self.assertAlmostEqual(float(normalized[3]), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
