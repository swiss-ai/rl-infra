import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile
import unittest

import yaml


IFGYM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IFGYM))
from judge_env import prepare_native_judge_env
SETUP = IFGYM.parent / "setup"

def script_path(name):
    return (SETUP if name in {"stage_chonk-kisti.sh", "prepare-kisti.sh"} else IFGYM) / name


SCRIPTS = (
    "kisti-env.sh",
    "chonk-9n-normal-kisti.sh",
    "chonk-12n-normal-kisti.sh",
    "apertus8b-debug-kisti.sh",
    "apertus8b-debug-3k-kisti.sh",
    "stage_chonk-kisti.sh",
    "prepare-kisti.sh",
)


@unittest.skipUnless(shutil.which("yq"), "launcher config checks require yq")
class TaskConfigLauncherTests(unittest.TestCase):
    def launch_fixture(self, *, judge=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            infra = root / "rl-infra"
            runtime = infra / "experts/instruction-following/scripts/runtime"
            runtime.mkdir(parents=True)
            shutil.copy2(IFGYM / "run.sh", runtime / "run.sh")
            config = infra / "backends/nemo-rl/config"
            config.mkdir(parents=True)
            shutil.copy2(IFGYM.parents[3] / "backends/nemo-rl/config/config.sh", config / "config.sh")
            expert = infra / "experts/instruction-following"
            (expert / "dev").mkdir(parents=True)
            source_expert = IFGYM.parents[3] / "experts/instruction-following"
            for relative in ("base.yaml", "dev/chonk-9n.yaml"):
                shutil.copy2(source_expert / relative, expert / relative)
            task = expert / "dev/chonk-9n.yaml"
            self.assertNotIn("context", yaml.safe_load(task.read_text()))
            expected = yaml.safe_load((expert / "base.yaml").read_text())
            (infra / "run.sh").write_text(
                '#!/usr/bin/env bash\nset -euo pipefail\n'
                'source "$(dirname "${BASH_SOURCE[0]}")/backends/nemo-rl/config/config.sh"\n'
                'config_resolve "$1" "$CAPTURE_CONFIG"\n'
                'printf "%s" "$IFGYM_MAX_TOTAL_SEQUENCE_LENGTH" > "$CAPTURE_CONTEXT"\n'
            )
            model = root / "model"
            model.mkdir()
            for name in ("config.json", "model.safetensors.index.json", "MODELING_SOURCE"):
                (model / name).write_text("{}\n")
            checkout = root / "checkout"
            checkout.mkdir()
            (checkout / ".ifgym-patch-stack").write_text("fixture\n")
            dataset = root / "data.jsonl"
            dataset.write_text("{}\n")
            captured_config, captured_context = root / "config.yaml", root / "context"
            env = {
                "PATH": os.environ["PATH"], "HOME": str(root / "home"), "USER": "fixture-user",
                "SITE": "hangang", "SCRATCH": str(root / "scratch"),
                "IFGYM_CHONK_MODEL_DIR": str(model), "IFGYM_NEMO_RL_DIR": str(checkout),
                "IFGYM_TRAIN_FILE": str(dataset), "IFGYM_VALIDATION_FILE": str(dataset),
                "CAPTURE_CONFIG": str(captured_config), "CAPTURE_CONTEXT": str(captured_context),
            }
            judge_path = root / "judge/env.yaml"
            if judge:
                (runtime / "judge_env.py").write_text(
                    'from pathlib import Path\nimport sys\n'
                    'root = Path(sys.argv[sys.argv.index("--secret-root") + 1])\n'
                    'root.mkdir(parents=True)\n(root / "env.yaml").write_text("{}\\n")\n'
                )
                env.update(IFGYM_JUDGE_ENV_ROOT=str(judge_path.parent),
                           IFGYM_RUNTIME_PYTHON=sys.executable)
            subprocess.run(["bash", str(runtime / "run.sh"), str(task)],
                           env=env, check=True, capture_output=True, text=True)
            return (captured_context.read_text(), yaml.safe_load(captured_config.read_text()),
                    expected, str(judge_path))

    def test_chonk_dev_task_inherits_context_before_launch(self):
        context, config, expected, _ = self.launch_fixture()
        self.assertEqual(context, str(expected["context"]))
        self.assertEqual(config["context"], expected["context"])

    def test_judge_overlay_preserves_inherited_gym_configs_in_order(self):
        context, config, expected, judge_path = self.launch_fixture(judge=True)
        inherited = expected["env"]["nemo_gym"]["config_paths"]
        self.assertEqual(len(inherited), 2)
        self.assertEqual(context, str(expected["context"]))
        self.assertEqual(config["env"]["nemo_gym"]["config_paths"], inherited + [judge_path])


class KistiLauncherTests(unittest.TestCase):
    def test_scripts_parse_as_bash(self):
        subprocess.run(["bash", "-n", *(str(script_path(name)) for name in SCRIPTS)], check=True)

    def test_kisti_defaults_ignore_generic_cscs_paths_and_account(self):
        env = os.environ.copy()
        env.update(
            USER="fixture-user",
            ACCOUNT="infra01",
            SCRATCH="/iopsstor/scratch/cscs/fixture-user",
            PROJECTS_DIR="/cscs/projects/fixture-user",
            KISTI_SCRATCH="/tmp/kisti-fixture/scratch",
            KISTI_PROJECTS_DIR="/tmp/kisti-fixture/home01/projects",
            KISTI_DATASET_ROOT="/tmp/kisti-fixture/datasets",
            KISTI_RUN_ROOT="/tmp/kisti-fixture/runs",
            KISTI_ARCHIVE_ROOT="/tmp/kisti-fixture/archive",
            KISTI_CHONK_SOURCE="/tmp/kisti-fixture/shared-model",
        )
        result = subprocess.run(
            ["bash", "-c", f'source "{IFGYM / "kisti-env.sh"}"; printf "%s\\n" "$SITE|$ACCOUNT|$SCRATCH|$PROJECTS_DIR|$IFGYM_OUTPUT_ROOT|$IFGYM_ARCHIVE_ROOT|$IFGYM_CHONK_MODEL_DIR"'],
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(
            result.stdout.strip(),
            "hangang|in0138|/tmp/kisti-fixture/scratch|/tmp/kisti-fixture/home01/projects|"
            "/tmp/kisti-fixture/runs|/tmp/kisti-fixture/archive|/tmp/kisti-fixture/scratch/models/apertus2-chonk-lc-iter3576",
        )

    def test_python_override_rejects_system_python_36(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_python = Path(directory) / "python36"
            fake_python.write_text("#!/bin/sh\necho 'Python 3.6.9'\n")
            fake_python.chmod(0o755)
            env = os.environ.copy()
            env["PY"] = str(fake_python)
            result = subprocess.run(
                ["bash", "-c", f'source "{IFGYM / "kisti-env.sh"}"; ifgym_kisti_python'],
                env=env,
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires Python 3.11+", result.stderr)

    def test_judge_env_bridge_writes_private_native_yaml_without_logging_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scratch = root / "scratch"
            secret_root = scratch / "ifgym/secrets/nonverifiable"
            source_env = root / ".env"
            source_env.write_text('SWISSAI_RESEARCH_API_KEY="fixture-secret-value"\n')
            source_env.chmod(0o600)
            checkout = root / "nemo-rl"
            checkout.mkdir()
            result = prepare_native_judge_env(
                dotenv_path=source_env,
                secret_root=secret_root,
                scratch_root=scratch,
                runtime_checkout=checkout,
                existing_roots="/existing/gym/root",
            )
            output = result / "env.yaml"
            self.assertEqual(result, secret_root)
            written = json.loads(output.read_text())
            self.assertEqual(written["judge_api_key"], "fixture-secret-value")
            resource = written["ifgym_resources_server"]["resources_servers"]["ifgym"]
            self.assertTrue(resource["judge_enabled"])
            self.assertEqual(resource["num_workers"], 1)
            self.assertEqual(resource["judge_max_concurrency"], 64)
            self.assertEqual(resource["judge_max_attempts"], 4)
            self.assertEqual(resource["judge_timeout_seconds"], 300)
            model = written["ifgym_judge_model"]["responses_api_models"]["openai_model"]
            self.assertEqual(model["num_workers"], 1)
            self.assertEqual(model["max_concurrent_requests"], 64)
            self.assertEqual(model["openai_api_key"], "${judge_api_key}")
            self.assertEqual(model["openai_base_url"], "https://api.swissai.svc.cscs.ch/v1")
            self.assertEqual(model["openai_model"], "SwissAI-Research/Qwen/Qwen3.8-27B")
            self.assertEqual(model["openai_max_retries"], 0)
            self.assertEqual(model["extra_body"]["chat_template_kwargs"]["enable_thinking"], False)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertEqual(secret_root.stat().st_mode & 0o777, 0o700)

    def test_judge_env_bridge_refuses_symlink_secret_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scratch = root / "scratch"
            secret_parent = scratch / "ifgym/secrets"
            secret_parent.mkdir(parents=True)
            outside = root / "outside"
            outside.mkdir()
            secret_root = secret_parent / "nonverifiable"
            secret_root.symlink_to(outside, target_is_directory=True)
            source_env = root / ".env"
            source_env.write_text('SWISSAI_RESEARCH_API_KEY="fixture-secret-value"\n')
            source_env.chmod(0o600)
            checkout = root / "nemo-rl"
            checkout.mkdir()
            with self.assertRaisesRegex(ValueError, "must not traverse symlinks"):
                prepare_native_judge_env(
                    dotenv_path=source_env,
                    secret_root=secret_root,
                    scratch_root=scratch,
                    runtime_checkout=checkout,
                    existing_roots="",
                )
            self.assertFalse((outside / "env.yaml").exists())

    def test_judge_env_bridge_refuses_to_shadow_existing_gym_env(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scratch = root / "scratch"
            secret_root = scratch / "ifgym/secrets/nonverifiable"
            source_env = root / ".env"
            source_env.write_text('SWISSAI_RESEARCH_API_KEY="fixture-secret-value"\n')
            source_env.chmod(0o600)
            checkout = root / "nemo-rl"
            existing_gym_root = checkout / "3rdparty/Gym-workspace/Gym"
            existing_gym_root.mkdir(parents=True)
            existing = existing_gym_root / "env.yaml"
            existing.write_text("policy_api_key: configured elsewhere\n")
            with self.assertRaisesRegex(ValueError, "another env.yaml"):
                prepare_native_judge_env(
                    dotenv_path=source_env,
                    secret_root=secret_root,
                    scratch_root=scratch,
                    runtime_checkout=checkout,
                    existing_roots="",
                )
            self.assertEqual(existing.read_text(), "policy_api_key: configured elsewhere\n")
            self.assertFalse((secret_root / "env.yaml").exists())

    def test_prepared_checkout_must_match_current_patch_fingerprint(self):
        infra = IFGYM.parents[3]
        apertus2 = infra / "backends/nemo-rl"
        patch_files = sorted((infra / "backends/nemo-rl/patches/ray-sub").glob("*.patch"))
        patch_files += sorted((apertus2 / "patches/nemo-rl").glob("*.patch"))
        fingerprint = hashlib.sha256(
            (apertus2 / "env/pin").read_bytes()
            + b"".join(path.read_bytes() for path in patch_files)
        ).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory) / "nemo-rl"
            (checkout / ".git").mkdir(parents=True)
            marker = checkout / ".ifgym-patch-stack"
            marker.write_text(fingerprint + "\n")
            env = os.environ.copy()
            env["KISTI_8B_CHECKOUT"] = str(checkout)
            valid = subprocess.run(
                [str(SETUP / "prepare-kisti.sh"), "apertus8b", "--dry-run"],
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertEqual(valid.returncode, 0, valid.stderr)
            marker.write_text("stale\n")
            stale = subprocess.run(
                [str(SETUP / "prepare-kisti.sh"), "apertus8b", "--dry-run"],
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertEqual(marker.read_text(), "stale\n")
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("not a valid prepared IFGym checkout", stale.stderr)

    def test_chonk_index_requires_each_readable_nonempty_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "config.json").write_text(
                '{"AutoModelForCausalLM": "modeling_apertus2.Apertus2ForCausalLM"}\n'
            )
            (model / "model.safetensors.index.json").write_text(
                '{"weight_map": {"weight": "missing.safetensors"}}\n'
            )
            (model / "MODELING_SOURCE").write_text("hfconverter c2ab4910948b\n")
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'source "{IFGYM / "kisti-env.sh"}"; ifgym_kisti_check_chonk_model "$1" "$2"',
                    "bash",
                    str(model),
                    "/usr/bin/python3.11",
                ],
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing, invalid, or empty shard", result.stderr)

    def test_apertus_launcher_checks_and_exports_configured_model_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            for task in ("single", "random", "correlated"):
                for split in ("train", "val", "test"):
                    path = dataset / task / split / "data.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("fixture\n")
            model = root / "apertus-model"
            model.mkdir()
            (model / "config.json").write_text("{}\n")
            (model / "model.safetensors.index.json").write_text(
                '{"weight_map": {"weight": "shard.safetensors"}}\n'
            )
            shard = root / "real-shard.safetensors"
            shard.write_text("fixture shard")
            (model / "shard.safetensors").symlink_to(shard)
            image = root / "image.sqsh"
            image.write_text("fixture image")
            captured = root / "captured.txt"
            fake_python = root / "python"
            fake_python.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = --version ]; then echo 'Python 3.11.0'; exit 0; fi\n"
                "if [ \"$1\" = -c ]; then exit 0; fi\n"
                "if [ \"$1\" = - ]; then exec /usr/bin/python3.11 \"$@\"; fi\n"
                "printf '%s\\n' \"$@\" > \"$KISTI_TEST_CAPTURE\"\n"
                "printf '%s\\n' \"$IFGYM_APERTUS_MODEL_DIR\" \"$IMAGE_WORK\" \"$IFGYM_IMAGE_WORK\" > \"$KISTI_TEST_ENV_CAPTURE\"\n"
            )
            fake_python.chmod(0o755)
            env = os.environ.copy()
            env.update(
                PY=str(fake_python),
                KISTI_SCRATCH=str(root / "scratch"),
                KISTI_DATASET_ROOT=str(dataset),
                KISTI_RUN_ROOT=str(root / "runs"),
                KISTI_APERTUS_MODEL_DIR=str(model),
                KISTI_IMAGE=str(image),
                KISTI_TEST_CAPTURE=str(captured),
                KISTI_TEST_ENV_CAPTURE=str(root / "env.txt"),
                KISTI_CHONK_SOURCE=str(root / "no-shared-chonk"),
            )
            subprocess.run(
                [str(IFGYM / "apertus8b-debug-kisti.sh"), "--dry-run", "--cached-limits"],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            runtime = (root / "env.txt").read_text().splitlines()
            args = captured.read_text().splitlines()
        self.assertEqual(runtime, [str(model), str(image), str(image)])
        self.assertIn("--site", args)

    def test_chonk_stager_uses_kisti_source_when_generic_src_is_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "shared-model"
            model.mkdir()
            (model / "config.json").write_text(
                '{"AutoModelForCausalLM": "modeling_apertus2.Apertus2ForCausalLM"}\n'
            )
            (model / "model.safetensors.index.json").write_text(
                '{"weight_map": {"weight": "shard.safetensors"}}\n'
            )
            (model / "shard.safetensors").write_text("fixture shard")
            (model / "MODELING_SOURCE").write_text("hfconverter c2ab4910948b\n")
            env = os.environ.copy()
            env.update(
                PY="/usr/bin/python3.11",
                KISTI_CHONK_SOURCE=str(model),
                KISTI_CHONK_MODEL_DIR=f"/scratch/{os.environ.get('USER', 'hanint14')}/staged-fixture",
                SRC="/cscs/inherited-model",
            )
            result = subprocess.run(
                [str(SETUP / "stage_chonk-kisti.sh"), "--dry-run"],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn(f"SRC={model} CHONK_MODEL_SRC={model}", result.stdout)
        self.assertNotIn("/cscs/inherited-model", result.stdout)

    def test_chonk_dry_run_forwards_hangang_runtime_and_path_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            for task in ("single", "random", "correlated"):
                for split in ("train", "val", "test"):
                    path = dataset / task / split / "data.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("fixture\n")
            model = root / "staged-model"
            model.mkdir()
            (model / "config.json").write_text(
                '{"AutoModelForCausalLM": "modeling_apertus2.Apertus2ForCausalLM"}\n'
            )
            (model / "model.safetensors.index.json").write_text(
                '{"weight_map": {"weight": "model-00001.safetensors"}}\n'
            )
            real_shard = root / "real-shard.safetensors"
            real_shard.write_text("fixture shard")
            (model / "model-00001.safetensors").symlink_to(real_shard)
            (model / "MODELING_SOURCE").write_text("hfconverter c2ab4910948b\n")
            image = root / "image.sqsh"
            image.write_text("fixture image")
            capture = root / "args.txt"
            captured_env = root / "env.txt"
            fake_python = root / "python"
            fake_python.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = --version ]; then echo 'Python 3.11.0'; exit 0; fi\n"
                "if [ \"$1\" = -c ]; then exit 0; fi\n"
                "if [ \"$1\" = - ]; then exec /usr/bin/python3.11 \"$@\"; fi\n"
                "printf '%s\\n' \"$@\" > \"$KISTI_TEST_CAPTURE\"\n"
                "printf '%s\\n' \"$IFGYM_CHONK_MODEL_DIR\" \"$APERTUS2_IMAGE_MASTER\" \"$APERTUS2_IMAGE_WORK\" \"$IMAGE_WORK\" \"$IFGYM_IMAGE_WORK\" \"${NEMO_RL_DIR:-}\" \"${EDF_NAME:-}\" \"${IFGYM_NEMO_RL_DIR:-}\" \"${IFGYM_EDF_NAME:-}\" > \"$KISTI_TEST_ENV_CAPTURE\"\n"
            )
            fake_python.chmod(0o755)
            env = os.environ.copy()
            env.update(
                PY=str(fake_python),
                USER="fixture-user",
                KISTI_SCRATCH=str(root / "scratch"),
                KISTI_DATASET_ROOT=str(dataset),
                KISTI_RUN_ROOT=str(root / "runs"),
                KISTI_CHONK_SOURCE=str(root / "missing-shared-source"),
                KISTI_CHONK_MODEL_DIR=str(model),
                KISTI_IMAGE=str(image),
                KISTI_TEST_CAPTURE=str(capture),
                KISTI_TEST_ENV_CAPTURE=str(captured_env),
                KISTI_ACCOUNT="project-test",
                KISTI_PARTITION="intTest-test",
                KISTI_JOB_TIME="11:00:00",
                IMAGE_WORK="/cscs/images/inherited.sqsh",
                NEMO_RL_DIR="/cscs/nemo-rl",
                EDF_NAME="cscs-edf",
                IFGYM_IMAGE_WORK="/cscs/images/ifgym.sqsh",
                IFGYM_NEMO_RL_DIR="/cscs/ifgym-nemo-rl",
                IFGYM_EDF_NAME="cscs-ifgym-edf",
            )
            subprocess.run(
                [str(IFGYM / "chonk-9n-normal-kisti.sh"), "--dry-run", "--cached-limits"],
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            args = capture.read_text().splitlines()
            actual_env = captured_env.read_text().splitlines()
        self.assertIn("--site", args)
        self.assertEqual(args[args.index("--site") + 1], "hangang")
        self.assertEqual(args[args.index("--partition") + 1], "intTest-test")
        self.assertEqual(args[args.index("--account") + 1], "project-test")
        self.assertEqual(args[args.index("--job-time") + 1], "11:00:00")
        self.assertEqual(args[args.index("--dataset-root") + 1], str(dataset))
        self.assertIn("--dry-run", args)
        self.assertIn("--cached-limits", args)
        self.assertEqual(actual_env[0], str(model))
        self.assertEqual(actual_env[1:5], [str(image)] * 4)
        self.assertEqual(actual_env[5:], ["", "", "", ""])


if __name__ == "__main__":
    unittest.main()
