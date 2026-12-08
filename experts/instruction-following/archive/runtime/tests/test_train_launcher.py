import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "train.sh"


class TrainLauncherTests(unittest.TestCase):
    def run_dry(self, *args):
        return subprocess.run(
            ["bash", str(SCRIPT), *args, "--dry-run"],
            text=True, capture_output=True, check=False,
        )


    def test_new_chonk_launch_defaults_to_v3_on_eleven_nodes(self):
        result = self.run_dry("--cluster", "clariden", "--dataset-root", "/tmp/generated")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--model chonk-v3", result.stdout)
        self.assertIn("chonk-lc-131k-v0.3-iter_0017903", result.stdout)





    def test_clariden_apertus_alias_uses_site_and_model_path(self):
        result = self.run_dry(
            "--cluster", "clariden", "--model", "apertus1.5",
            "--dataset-root", "/tmp/generated", "--nodes", "1",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--model apertus8b", result.stdout)
        self.assertIn("--site alps", result.stdout)
        self.assertIn("--partition highprio", result.stdout)
        self.assertIn("--qos highprio2", result.stdout)
        self.assertIn("IFGYM_APERTUS_MODEL_DIR=", result.stdout)
        self.assertIn("/users/emma_anastassova/miniconda3/envs/ifgym/bin/python", result.stdout)

    def test_cluster_commands_select_distinct_sites_and_qos(self):
        for cluster, site in (("clariden", "alps"),):
            with self.subTest(cluster=cluster):
                result = subprocess.run(
                    ["bash", str(SCRIPT.parent / f"launch-{cluster}.sh"),
                     "--model", "apertus8b", "--dataset-root", "/tmp/generated", "--dry-run"],
                    text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"--site {site}", result.stdout)
                self.assertEqual("--qos highprio2" in result.stdout, cluster == "clariden")

    def test_required_root_and_argument_errors_are_clear(self):
        self.assertIn("--dataset-root is required", self.run_dry().stderr)
        missing = subprocess.run(["bash", str(SCRIPT), "--model"], text=True, capture_output=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("--model requires a value", missing.stderr)
        unknown = subprocess.run(["bash", str(SCRIPT), "--typo"], text=True, capture_output=True)
        self.assertEqual(unknown.returncode, 2)
        self.assertIn("use -- before workflow.py options", unknown.stderr)




if __name__ == "__main__":
    unittest.main()
