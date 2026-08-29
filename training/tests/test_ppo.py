from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import onnx

from training.ppo import PPOAgent


class PPOTests(unittest.TestCase):
    def test_torchrl_update_and_checkpoint_round_trip(self) -> None:
        agent = PPOAgent(obs_dim=5, act_dim=3, hidden_size=16, train_epochs=2, batch_size=4, seed=11)
        for index in range(12):
            observation = [index / 10.0, 0.1, -0.2, 0.3, 1.0]
            action, log_prob, value = agent.select_action(observation)
            agent.buffer.add(observation, action, log_prob, 1.0 + index * 0.1, 0.5, value)
        stats = agent.update()
        self.assertEqual(agent.policy_version, 1)
        self.assertTrue(all(math.isfinite(value) for value in stats.values()))
        clone = PPOAgent(obs_dim=5, act_dim=3, hidden_size=16, train_epochs=2, batch_size=4, seed=22)
        clone.load_checkpoint_state(agent.checkpoint_state())
        self.assertEqual(clone.policy_version, agent.policy_version)

    def test_onnx_export_writes_browser_policy(self) -> None:
        agent = PPOAgent(obs_dim=5, act_dim=3, hidden_size=8, train_epochs=1, batch_size=2, seed=3)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "policy.onnx"
            agent.export_onnx(str(destination))
            self.assertGreater(destination.stat().st_size, 0)
            onnx.checker.check_model(onnx.load(destination))

    def test_scratch_cnn_updates_and_round_trips(self) -> None:
        width = 64
        height = 48
        frame_stack = 2
        obs_dim = width * height * 3 * frame_stack + 1
        options = {
            "obs_dim": obs_dim,
            "act_dim": 3,
            "hidden_size": 32,
            "train_epochs": 1,
            "batch_size": 2,
            "encoder_type": "cnn",
            "image_width": width,
            "image_height": height,
            "frame_stack": frame_stack,
            "extra_obs_dim": 1,
        }
        agent = PPOAgent(**options)
        observation = [0.5] * obs_dim
        encoder_calls = 0

        def count_encoder_calls(_module, _inputs, _output) -> None:
            nonlocal encoder_calls
            encoder_calls += 1

        hook = agent.model.policy.encoder.register_forward_hook(count_encoder_calls)
        agent.select_action(observation)
        hook.remove()
        self.assertEqual(encoder_calls, 1)
        for _ in range(4):
            action, log_prob, value = agent.select_action(observation)
            agent.buffer.add(agent.pack_observation(observation), action, log_prob, 1.0, 0.5, value)
        stats = agent.update()
        self.assertTrue(all(math.isfinite(value) for value in stats.values()))
        clone = PPOAgent(**options)
        clone.load_checkpoint_state(agent.checkpoint_state())
        self.assertEqual(clone.policy_version, 1)


if __name__ == "__main__":
    unittest.main()
