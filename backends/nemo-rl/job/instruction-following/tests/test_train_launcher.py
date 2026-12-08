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

    def test_editable_launcher_pins_kisti_full_run_defaults_and_preserves_clariden(self):
        launcher = SCRIPT.parent / "launch_training.sh"
        text = launcher.read_text()
        self.assertIn('CLUSTER="kisti"', text)
        self.assertIn('ROLLOUT_SAVE_INTERVAL="10"', text)
        self.assertIn('if [[ "$CLUSTER" != "clariden" ]]; then', text)
        self.assertIn('--validation-file "/scratch/${USER}/ifgym/validation-subsets/val1000-20261117-0009.jsonl"', text)
        self.assertIn('--phases single multi', SCRIPT.read_text())
        self.assertIn('SITE=hangang', SCRIPT.read_text())

    def test_kisti_chonk_defaults_cache_and_requires_explicit_limits(self):
        missing = self.run_dry("--dataset-root", "/tmp/generated", "--model", "chonk-v2",
                               "--rollout-save-interval", "200")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("requires --setup-inode-budget", missing.stderr)

        result = self.run_dry(
            "--cluster", "kisti", "--model", "chonk-v2",
            "--dataset-root", "/tmp/generated", "--nodes", "12",
            "--rollout-save-interval", "200", "--setup-inode-budget", "35000",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--model chonk-12n", result.stdout)
        self.assertIn("--rollout-save-interval 200", result.stdout)
        self.assertIn("--setup-inode-budget 35000", result.stdout)
        self.assertIn("--shared-dataset-cache", result.stdout)
        self.assertIn("--reusable-gym-environment", result.stdout)
        self.assertIn("--allow-unarchived", result.stdout)
        self.assertIn("/models/chonk-lc-16k-v0.2-iter_0018315-ifgym", result.stdout)
        self.assertIn("/appsdata/hanint05/hf-exports/bridge/chonk-lc-16k-v0.2-iter_0018315", result.stdout)
        self.assertIn("compatibility is unverified", result.stdout)

    def test_kisti_apertus_preserves_runtime_flags_and_budget_default(self):
        result = self.run_dry(
            "--cluster", "kisti", "--model", "apertus8b",
            "--dataset-root", "/tmp/generated",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--final-checkpoint-only", result.stdout)
        for flag in ("--single-allocation", "--allow-unarchived",
                     "--shared-dataset-cache", "--eager-vllm", "--reusable-gym-environment",
                     "--setup-inode-budget 20000"):
            self.assertIn(flag, result.stdout)
        self.assertIn("KISTI_APERTUS_MODEL_DIR=", result.stdout)
        self.assertIn("IFGYM_APERTUS_MODEL_DIR=", result.stdout)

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
        for cluster, site in (("clariden", "alps"), ("kisti", "hangang")):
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

    def test_chonk_versions_stage_the_selected_export_before_workflow(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scripts = root / "rl-infra/backends/nemo-rl/job/instruction-following"
            scripts.mkdir(parents=True)
            shutil.copy2(SCRIPT, scripts / "train.sh")
            mappings = root / "rl-infra/backends/nemo-rl/setup/instruction-following"
            mappings.mkdir(parents=True)
            original_map = SCRIPT.parents[2] / "setup/instruction-following/chonk-models.sh"
            shutil.copy2(original_map, mappings / "chonk-models.sh")
            (scripts / "kisti-env.sh").write_text(
                'KISTI_CHONK_MODEL_DIR=/legacy/default\n'
                'ifgym_kisti_python() { printf "%s\\n" "$PY"; }\n'
                'ifgym_kisti_check_dependencies() { :; }\n'
                'ifgym_kisti_ensure_yq() { :; }\n'
                'ifgym_kisti_validate_inputs() { printf "check=%s\\n" "$1" >> "$CAPTURE"; }\n'
            )
            (mappings / "stage_chonk-kisti.sh").write_text(
                'printf "stage=%s\\nsource=%s\\ndestination=%s\\n" '
                '"$KISTI_CHONK_VERSION" "$KISTI_CHONK_SOURCE" "$KISTI_CHONK_STAGE_DIR" >> "$CAPTURE"\n'
            )
            fake_python = root / "python"
            fake_python.write_text('#!/bin/bash\nprintf "workflow=%s\\n" "$IFGYM_CHONK_MODEL_DIR" >> "$CAPTURE"\n')
            fake_python.chmod(0o755)
            for version, basename in (("chonk-v1", "chonk-lc-16k-v0.1-ep1-iter_0019374"),
                                      ("chonk-v2", "chonk-lc-16k-v0.2-iter_0018315")):
                capture = root / (version + ".txt")
                env = {**os.environ, "PY": str(fake_python), "CAPTURE": str(capture),
                       "USER": "hanint14", "KISTI_SCRATCH": str(root / "scratch")}
                for key in ("KISTI_CHONK_MODEL_DIR", "KISTI_CHONK_SOURCE", "KISTI_CHONK_STAGE_DIR"):
                    env.pop(key, None)
                result = subprocess.run(
                    ["bash", str(scripts / "train.sh"), "--model", version, "--dataset-root", "/tmp/fixture",
                     "--rollout-save-interval", "100", "--setup-inode-budget", "1000"],
                    env=env, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                text = capture.read_text()
                self.assertLess(text.index("check=inputs-only"), text.index("stage="))
                self.assertLess(text.index("stage="), text.index("workflow="))
                self.assertIn(f"stage={version}", text)
                self.assertIn(f"/models/{basename}-ifgym", text)
                self.assertNotIn("iter3576", text)
            custom_capture = root / "custom.txt"
            env.update(CAPTURE=str(custom_capture), KISTI_CHONK_SOURCE=str(root / "custom-export"),
                       KISTI_CHONK_STAGE_DIR=str(root / "custom-overlay"))
            result = subprocess.run(
                ["bash", str(scripts / "train.sh"), "--model", "chonk-v2", "--dataset-root", "/tmp/fixture",
                 "--rollout-save-interval", "100", "--setup-inode-budget", "1000"],
                env=env, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            text = custom_capture.read_text()
            self.assertIn(f"source={root / 'custom-export'}", text)
            self.assertIn(f"workflow={root / 'custom-overlay'}", text)

    def test_actual_kisti_exec_exports_apertus_paths_without_external_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_script_dir = root / "ifgym"
            fake_script_dir.mkdir()
            shutil.copy2(SCRIPT, fake_script_dir / "train.sh")
            (fake_script_dir / "kisti-env.sh").write_text(
                'ifgym_kisti_python() { printf "%s\\n" "$PY"; }\n'
                'ifgym_kisti_check_dependencies() { :; }\n'
                'ifgym_kisti_ensure_yq() { :; }\n'
                'ifgym_kisti_validate_inputs() {\n'
                '  [[ "$1" == apertus8b ]] && [[ "$KISTI_APERTUS_MODEL_DIR" == "$EXPECTED_MODEL" ]] && '
                '[[ "$IFGYM_APERTUS_MODEL_DIR" == "$EXPECTED_MODEL" ]] && return 0\n'
                '  echo "unexpected mock validation inputs" >&2; return 1\n'
                '}\n'
            )
            fake_python = root / "fake-python"
            capture = root / "captured.txt"
            fake_python.write_text(
                '#!/usr/bin/env bash\n'
                'printf "%s\\n" "$@" > "$CAPTURE"\n'
                'printf "KISTI=%s\\nIFGYM=%s\\n" "$KISTI_APERTUS_MODEL_DIR" "$IFGYM_APERTUS_MODEL_DIR" >> "$CAPTURE"\n'
                'printf "RUNTIME=%s\\nPROJECTS=%s\\nREADY=%s\\n" "$IFGYM_NEMO_RL_DIR" "$IFGYM_PROJECTS_DIR" "$IFGYM_RUNTIME_READY" >> "$CAPTURE"\n'
            )
            fake_python.chmod(0o755)
            model_path = str(root / "chosen-model")
            env = os.environ.copy()
            env.update(PY=str(fake_python), CAPTURE=str(capture), EXPECTED_MODEL=model_path,
                       USER="unit-test-user", RUN_ID="launcher-test",
                       KISTI_RUNTIME_CHECKOUT=str(root / "runtime"),
                       KISTI_RUNTIME_PROJECTS_DIR=str(root / "projects"))
            result = subprocess.run(
                ["bash", str(fake_script_dir / "train.sh"), "--cluster", "kisti", "--model", "apertus8b",
                 "--dataset-root", str(root / "dataset"), "--model-path", model_path],
                text=True, capture_output=True, env=env, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            captured = capture.read_text()
            self.assertIn(f"KISTI={model_path}", captured)
            self.assertIn(f"IFGYM={model_path}", captured)
            self.assertIn("--setup-inode-budget", captured)
            self.assertIn("20000", captured)
            self.assertIn(f"RUNTIME={root / 'runtime'}", captured)
            self.assertIn(f"PROJECTS={root / 'projects'}", captured)
            self.assertIn("READY=1", captured)


if __name__ == "__main__":
    unittest.main()
