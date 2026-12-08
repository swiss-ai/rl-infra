"""Check that the HANGANG profile forwards its site identity into Pyxis."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parents[1]
INFRA = HERE.parents[3]
sys.path.insert(0, str(HERE))

from kisti_runtime import blob, expected_stack, reverse_patch_check


class KistiSiteRuntimeTests(unittest.TestCase):
    def test_patch_stack_uses_restructured_pin_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            backend = repo / "rl-infra/backends/nemo-rl"
            contents = {
                "env/pin": "pinned inputs\n",
                "patches/ray-sub/0002-second.patch": "second ray patch\n",
                "patches/ray-sub/0001-first.patch": "first ray patch\n",
                "patches/nemo-rl/0072-if.patch": "IF patch\n",
                "patches/nemo-rl/0001-first.patch": "first NeMo patch\n",
            }
            for name, content in contents.items():
                path = backend / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            ordered = ("env/pin", "patches/ray-sub/0001-first.patch",
                       "patches/ray-sub/0002-second.patch", "patches/nemo-rl/0001-first.patch",
                       "patches/nemo-rl/0072-if.patch")
            expected = hashlib.sha256("".join(contents[name] for name in ordered).encode()).hexdigest()
            self.assertEqual(expected_stack(repo), expected)

    def test_megatron_ledger_accepts_overlapping_patches_and_rejects_stale_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout, patches = root / "checkout", root / "patches"
            checkout.mkdir()
            patches.mkdir()
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            (checkout / "value.txt").write_text("third\n")
            for number, before, after in ((1, "first", "second"), (2, "second", "third")):
                (patches / f"{number:04d}.patch").write_text(
                    "diff --git a/value.txt b/value.txt\n"
                    "--- a/value.txt\n+++ b/value.txt\n@@ -1 +1 @@\n"
                    f"-{before}\n+{after}\n"
                )
            self.assertFalse(reverse_patch_check(checkout, patches, use_ledger=True))
            first, second = sorted(patches.glob("*.patch"))
            ledger = checkout / ".git/rl-infra-applied"
            ledger.write_text(f"{blob(first)}\n{blob(second)}\n")
            self.assertTrue(reverse_patch_check(checkout, patches, use_ledger=True))
            self.assertFalse(reverse_patch_check(checkout, patches))
            ledger.write_text(f"{blob(first)}\n")
            self.assertTrue(reverse_patch_check(checkout, patches, use_ledger=True))
            first.write_text(first.read_text().replace("+second", "+stale"))
            self.assertFalse(reverse_patch_check(checkout, patches, use_ledger=True))

    def test_pyxis_forwards_native_gym_roots_when_configured(self):
        command = f'''
export SITE=hangang BACKEND_DIR="{INFRA}/backends/nemo-rl" OUT=/tmp/ifgym-pyxis-env-check
export NEMO_GYM_EXTRA_ROOTS="/scratch/fixture/secrets:/existing/gym/root"
source "{INFRA}/sites/load.sh"
rl_infra_load
SITE_PRELOAD=()
source "$BACKEND_DIR/config/container.sh"
container_pyxis_env
printf '%s\n%s\n' "$NEMO_GYM_EXTRA_ROOTS" "$PYXIS_EXTRA_ARGS"
'''
        result = subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True)
        roots, flags = result.stdout.splitlines()
        self.assertEqual(roots, "/scratch/fixture/secrets:/existing/gym/root")
        self.assertRegex(flags, r"--container-env=[^ ]*(?:^|,)NEMO_GYM_EXTRA_ROOTS(?:,|$)")

    def test_pyxis_merges_site_gym_roots_after_inherited_roots(self):
        command = f'''
export SITE=hangang BACKEND_DIR="{INFRA}/backends/nemo-rl" OUT=/tmp/ifgym-pyxis-env-check
export NEMO_GYM_EXTRA_ROOTS="/scratch/fixture/secrets:/existing/gym/root"
source "{INFRA}/sites/load.sh"
rl_infra_load
SITE_ENV+=("NEMO_GYM_EXTRA_ROOTS=/site/gym/root")
SITE_PRELOAD=()
source "$BACKEND_DIR/config/container.sh"
container_pyxis_env
printf '%s\n%s\n' "$NEMO_GYM_EXTRA_ROOTS" "$PYXIS_EXTRA_ARGS"
'''
        result = subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True)
        roots, flags = result.stdout.splitlines()
        self.assertEqual(roots, "/scratch/fixture/secrets:/existing/gym/root:/site/gym/root")
        self.assertRegex(flags, r"--container-env=[^ ]*(?:^|,)NEMO_GYM_EXTRA_ROOTS(?:,|$)")

    def test_pyxis_rejects_late_judge_env_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            late_root = root / "late-root"
            late_root.mkdir()
            (late_root / "env.yaml").write_text("site_setting: value\n")
            runtime = root / "runtime"
            runtime.mkdir()
            secret_root = root / "secret-root"
            secret_root.mkdir()
            (secret_root / "env.yaml").write_text("judge_api_key: fixture\n")
            env = os.environ.copy()
            env.update(IFGYM_JUDGE_ENV_ROOT=str(secret_root), IFGYM_NEMO_RL_DIR=str(runtime))
            command = f'''
unset NEMO_GYM_EXTRA_ROOTS
export SITE=hangang BACKEND_DIR="{INFRA}/backends/nemo-rl" OUT=/tmp/ifgym-pyxis-env-check
source "{INFRA}/sites/load.sh"
rl_infra_load
SITE_ENV+=("NEMO_GYM_EXTRA_ROOTS={late_root}")
SITE_PRELOAD=()
source "$BACKEND_DIR/config/container.sh"
if container_pyxis_env; then printf 'unexpectedly-accepted\n'; else printf 'rejected\n'; fi
'''
            result = subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(), "rejected")
        self.assertIn("would hide existing Gym env.yaml", result.stderr)

    def test_pyxis_does_not_add_gym_roots_when_unset(self):
        command = f'''
unset NEMO_GYM_EXTRA_ROOTS
export SITE=hangang BACKEND_DIR="{INFRA}/backends/nemo-rl" OUT=/tmp/ifgym-pyxis-env-check
source "{INFRA}/sites/load.sh"
rl_infra_load
SITE_PRELOAD=()
source "$BACKEND_DIR/config/container.sh"
container_pyxis_env
printf '%s\n' "$PYXIS_EXTRA_ARGS"
'''
        result = subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True)
        self.assertNotRegex(result.stdout, r"(?:^|,)NEMO_GYM_EXTRA_ROOTS(?:,|$)")

    def test_pyxis_forwards_explicit_wandb_base_url(self):
        command = (
            f"export SITE=hangang BACKEND_DIR=\"{INFRA}/backends/nemo-rl\" OUT=/tmp/ifgym-pyxis-env-check\n"
            "export WANDB_BASE_URL=\"https://api.forge.coreweave.com\"\n"
            f"source \"{INFRA}/sites/load.sh\"\n"
            "rl_infra_load\n"
            "SITE_PRELOAD=()\n"
            "source \"$BACKEND_DIR/config/container.sh\"\n"
            "container_pyxis_env\n"
            "printf \"%s\\n%s\\n\" \"$WANDB_BASE_URL\" \"$PYXIS_EXTRA_ARGS\"\n"
        )
        result = subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True)
        base_url, flags = result.stdout.splitlines()
        self.assertEqual(base_url, "https://api.forge.coreweave.com")
        self.assertRegex(flags, r"--container-env=[^ ]*(?:^|,)WANDB_BASE_URL(?:,|$)")

    def test_pyxis_container_environment_includes_hangang_site(self):
        command = f'''
export SITE=hangang BACKEND_DIR="{INFRA}/backends/nemo-rl" OUT=/tmp/ifgym-pyxis-env-check
source "{INFRA}/sites/load.sh"
rl_infra_load
SITE_PRELOAD=()
source "$BACKEND_DIR/config/container.sh"
container_pyxis_env
printf '%s\\n%s\\n' "$SITE" "$PYXIS_EXTRA_ARGS"
'''
        result = subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True)
        site, flags = result.stdout.splitlines()
        self.assertEqual(site, "hangang")
        self.assertRegex(flags, r"--container-env=[^ ]*(?:^|,)SITE(?:,|$)")


if __name__ == "__main__":
    unittest.main()
