from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

from training.features import flatten_state, observation_feature_names
from training.tests.common import sample_state


class FeatureTests(unittest.TestCase):
    def test_observation_schema_has_fixed_wheels_and_applied_controls(self) -> None:
        observation = flatten_state(sample_state())
        self.assertEqual(len(observation), 37)
        self.assertEqual(len(observation), len(observation_feature_names(9)))
        self.assertEqual(observation[-12:-8], [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(observation[-4:], [1.0, 0.0, 0.0, 1.0])

    def test_browser_and_python_feature_extractors_match(self) -> None:
        state = sample_state()
        module_path = Path(__file__).resolve().parents[1] / "web" / "features.js"
        script = (
            "import {flattenTrainingState} from "
            + json.dumps(module_path.as_uri())
            + "; process.stdout.write(JSON.stringify(flattenTrainingState(JSON.parse(process.argv[1]))));"
        )
        completed = subprocess.run(
            ["node", "--input-type=module", "-e", script, json.dumps(state)],
            check=True,
            capture_output=True,
            text=True,
        )
        browser_observation = json.loads(completed.stdout)
        python_observation = flatten_state(state)
        self.assertEqual(len(browser_observation), len(python_observation))
        for browser_value, python_value in zip(browser_observation, python_observation):
            self.assertAlmostEqual(browser_value, python_value, places=6)


if __name__ == "__main__":
    unittest.main()
