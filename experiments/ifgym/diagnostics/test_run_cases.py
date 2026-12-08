# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the one-allocation diagnostic orchestrator."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("run_cases.py")
SPEC = importlib.util.spec_from_file_location("ifgym_run_cases_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class RunCasesTests(unittest.TestCase):
    def test_driver_config_and_overrides_are_forwarded(self):
        with patch.object(sys, "argv", [str(SCRIPT), "--config", "/tmp/base.yaml", "cluster.num_nodes=1", "logger.log_dir=/tmp/log"]), patch.dict(
            os.environ,
            {"IFGYM_CASE_CACHE": "/tmp/cache.pt", "IFGYM_CASE_OUTPUT_DIR": "/tmp/out"},
        ):
            args, overrides = runner.parse_args()
        self.assertEqual(args.base_config, "/tmp/base.yaml")
        self.assertEqual(overrides, ["cluster.num_nodes=1", "logger.log_dir=/tmp/log"])

    def test_failed_case_is_recorded_and_later_cases_continue(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "base.yaml"
            config.write_text("defaults: []\n", encoding="utf-8")
            cache = root / "cache.pt"
            output = root / "out"
            env = {
                "IFGYM_CASE_CACHE": str(cache),
                "IFGYM_CASE_OUTPUT_DIR": str(output),
                "IFGYM_JOB_END_EPOCH": "9999999999",
            }
            results = [
                subprocess.CompletedProcess([], 7),
                subprocess.CompletedProcess([], 0),
                subprocess.CompletedProcess([], 0),
                subprocess.CompletedProcess([], 0),
            ]
            commands = []
            def fake_run(command, **_kwargs):
                commands.append(command)
                return results.pop(0)

            with patch.dict(os.environ, env), patch.object(
                sys, "argv", [str(SCRIPT), "--config", str(config)]
            ), patch.object(runner.subprocess, "run", side_effect=fake_run), patch.object(
                runner, "wait_for_cleanup", return_value=True
            ):
                status = runner.main()

            self.assertEqual(status, 7)
            self.assertEqual(len(commands), 4)
            self.assertEqual(
                [commands[i][commands[i].index("--case") + 1] for i in range(4)],
                list(runner.CASES),
            )
            summary = (output / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("16k-pack32k\tfailed\t7", summary)
            self.assertIn("32k-sdpa\tpassed\t0", summary)

    def test_case_timeout_is_capped_and_later_cases_continue_after_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "base.yaml"
            config.write_text("defaults: []\n", encoding="utf-8")
            cache = root / "cache.pt"
            output = root / "out"
            env = {
                "IFGYM_CASE_CACHE": str(cache),
                "IFGYM_CASE_OUTPUT_DIR": str(output),
                "IFGYM_JOB_END_EPOCH": "9999999999",
            }
            commands = []

            def fake_run(command, **kwargs):
                commands.append((command, kwargs))
                if len(commands) == 1:
                    raise subprocess.TimeoutExpired(command, kwargs["timeout"])
                return subprocess.CompletedProcess(command, 0)

            with patch.dict(os.environ, env), patch.object(
                sys, "argv", [str(SCRIPT), "--config", str(config)]
            ), patch.object(runner, "CASE_TIMEOUT_SECONDS", 900), patch.object(
                runner.subprocess, "run", side_effect=fake_run
            ), patch.object(runner, "wait_for_cleanup", return_value=True):
                status = runner.main()

            self.assertEqual(status, 124)
            self.assertEqual(len(commands), 4)
            self.assertEqual(commands[0][1]["timeout"], 900)
            summary = (output / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("16k-pack32k\ttimed-out\t124", summary)
            self.assertIn("32k-sdpa\tpassed\t0", summary)

    def test_cleanup_requires_all_four_gpu_slots(self):
        with patch.object(runner.subprocess, "run", side_effect=[
            subprocess.CompletedProcess([], 0, "3.0\n", ""),
        ]):
            self.assertFalse(runner.gpu_resources_recovered())


if __name__ == "__main__":
    unittest.main()
