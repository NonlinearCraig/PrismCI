"""Exercise the public commands without model access or third-party packages."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import prismci


class CommandTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(Path(prismci.__file__).resolve()), *args],
            capture_output=True, text=True, timeout=60,
        )

    def test_itineraries(self):
        for task_id, target in [("BJ_S1_003", "origin"), ("SG_S4_U05_D4", "home")]:
            with self.subTest(task_id=task_id):
                result = self.invoke("task", task_id)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads(result.stdout)
                self.assertEqual(data["task_id"], task_id)
                self.assertEqual(data["posterior_target"], target)
                self.assertEqual(data["tools"][-2:], ["book_restaurant", "book_ride"])
                self.assertTrue(0 <= data["r500"] <= 1)

    def test_unknown_task(self):
        result = self.invoke("task", "UNKNOWN")
        self.assertEqual(result.returncode, 2)
        self.assertIn("UNKNOWN", result.stderr)

    def test_prepare_keeps_experiments_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.object(prismci, "ROOT", root):
                prismci.prepare()
                experiment = root / "runs/experiment"
                self.assertTrue((experiment / "data/mobility_ci_bench/test_400.jsonl").is_file())
                self.assertTrue((experiment / "evaluation/run_main_rq1.py").is_file())
                self.assertFalse((experiment / "outputs").exists())
                with self.assertRaises(ValueError):
                    prismci.prepare()


if __name__ == "__main__":
    unittest.main()
