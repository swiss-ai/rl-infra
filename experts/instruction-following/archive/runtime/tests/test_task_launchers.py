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
    "launch-kisti.sh",
    "train.sh",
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
            for relative in ("base.yaml", "dev/chonk-v3-14n.yaml"):
                shutil.copy2(source_expert / relative, expert / relative)
            task = expert / "dev/chonk-v3-14n.yaml"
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
        self.assertEqual(len(inherited), 3)
        self.assertTrue(inherited[-1].endswith("/scripts/configs/policy-context.yaml"))
        self.assertEqual(context, str(expected["context"]))
        self.assertEqual(config["env"]["nemo_gym"]["config_paths"], inherited + [judge_path])


class KistiLauncherTests(unittest.TestCase):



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







if __name__ == "__main__":
    unittest.main()
