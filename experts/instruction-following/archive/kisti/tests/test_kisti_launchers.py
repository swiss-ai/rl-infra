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


EXPERT = Path(__file__).resolve().parents[3]
IFGYM = EXPERT / "scripts/runtime"
KISTI_RUNTIME = EXPERT / "archive/kisti/runtime"
sys.path.insert(0, str(IFGYM))
from judge_env import prepare_native_judge_env
SETUP = EXPERT / "archive/kisti/setup"

def script_path(name):
    return (SETUP if name in {"stage_chonk-kisti.sh", "prepare-kisti.sh"} else KISTI_RUNTIME) / name


SCRIPTS = (
    "kisti-env.sh",
    "launch-kisti.sh",
    "train.sh",
    "stage_chonk-kisti.sh",
    "prepare-kisti.sh",
)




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
            ["bash", "-c", f'source "{KISTI_RUNTIME / "kisti-env.sh"}"; printf "%s\\n" "$SITE|$ACCOUNT|$SCRATCH|$PROJECTS_DIR|$IFGYM_OUTPUT_ROOT|$IFGYM_ARCHIVE_ROOT|$IFGYM_CHONK_MODEL_DIR"'],
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(
            result.stdout.strip(),
            "hangang|in0138|/tmp/kisti-fixture/scratch|/tmp/kisti-fixture/home01/projects|"
            "/tmp/kisti-fixture/runs|/tmp/kisti-fixture/archive|/tmp/kisti-fixture/scratch/models/chonk-lc-131k-v0.3-iter_0017903-ifgym",
        )

    def test_python_override_rejects_system_python_36(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_python = Path(directory) / "python36"
            fake_python.write_text("#!/bin/sh\necho 'Python 3.6.9'\n")
            fake_python.chmod(0o755)
            env = os.environ.copy()
            env["PY"] = str(fake_python)
            result = subprocess.run(
                ["bash", "-c", f'source "{KISTI_RUNTIME / "kisti-env.sh"}"; ifgym_kisti_python'],
                env=env,
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires Python 3.11+", result.stderr)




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
                    f'source "{KISTI_RUNTIME / "kisti-env.sh"}"; ifgym_kisti_check_chonk_model "$1" "$2"',
                    "bash",
                    str(model),
                    "/usr/bin/python3.11",
                ],
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing, invalid, or empty shard", result.stderr)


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



if __name__ == "__main__":
    unittest.main()
