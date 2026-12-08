"""Low-I/O preload reuse and checkpoint-path selection tests."""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch


REPO = Path(__file__).resolve().parents[6]
CONTAINER_SH = REPO / "rl-infra/backends/nemo-rl/config/container.sh"
LAUNCH_SH = REPO / "rl-infra/backends/nemo-rl/launch.sh"


class KistiOutputPathTests(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(os.environ, {
            "EXPERT_DIR": str(REPO / "rl-infra/experts/instruction-following"),
        })
        settings.start()
        self.addCleanup(settings.stop)

    def _fake_gcc(self, root: Path) -> Path:
        compiler = root / "fake-gcc"
        compiler.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "case \"${1:-}\" in\n"
            "  -dumpfullversion) printf '%s\\n' \"${FAKE_GCC_VERSION:-13.2.0}\"; exit 0 ;;\n"
            "  -dumpmachine) printf '%s\\n' \"${FAKE_GCC_TARGET:-aarch64-unknown-linux-gnu}\"; exit 0 ;;\n"
            "esac\n"
            "output=\n"
            "while (($#)); do\n"
            "  if [[ \"$1\" == -o ]]; then shift; output=\"$1\"; fi\n"
            "  shift\n"
            "done\n"
            "printf 'compile\\n' >> \"${FAKE_GCC_LOG}\"\n"
            "printf 'test shared object %s\\n' \"${FAKE_GCC_VERSION:-13.2.0}\" > \"$output\"\n",
            encoding="utf-8",
        )
        compiler.chmod(0o755)
        return compiler

    def test_cached_preload_is_reused_and_identity_changes_publish_new_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "strtok_ts.c"
            source.write_text("int first_source;\n", encoding="utf-8")
            compiler = self._fake_gcc(root)
            compile_log = root / "compile.log"
            cache = root / "preload-cache"
            env = os.environ.copy()
            env["FAKE_GCC_LOG"] = str(compile_log)
            script = (
                f"source {str(CONTAINER_SH)!r}\n"
                "container_cached_preload \"$1\" \"$2\" \"$3\" image-v1\n"
                "container_cached_preload \"$1\" \"$2\" \"$3\" image-v1\n"
                "container_cached_preload \"$1\" \"$2\" \"$3\" image-v2\n"
            )
            result = subprocess.run(
                ["bash", "-c", script, "bash", str(source), str(cache), str(compiler)],
                env=env, text=True, capture_output=True, check=True,
            )
            paths = result.stdout.splitlines()
            self.assertEqual(paths[0], paths[1])
            self.assertNotEqual(paths[0], paths[2])
            self.assertEqual(compile_log.read_text(encoding="utf-8").splitlines(), ["compile", "compile"])
            self.assertTrue(Path(paths[0]).is_file())
            self.assertTrue(Path(paths[2]).is_file())

    def test_hangang_uses_shared_cache_while_other_sites_keep_per_run_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root = root / "source"
            source_root.mkdir()
            (source_root / "strtok_ts.c").write_text("int source;\n", encoding="utf-8")
            compiler = self._fake_gcc(root)
            image = root / "image.sqsh"
            image.write_text("image identity fixture\n", encoding="utf-8")
            env = os.environ.copy()
            (root / "gcc").symlink_to(compiler)
            env["PATH"] = str(root) + os.pathsep + env["PATH"]
            env["FAKE_GCC_LOG"] = str(root / "compile.log")
            env["TEST_CACHE_ROOT"] = str(root / "shared-cache")
            script = (
                f"source {str(CONTAINER_SH)!r}\n"
                "container_hangang_preload_cache_root() { printf '%s\\n' \"$TEST_CACHE_ROOT\"; }\n"
                "_RL_INFRA_ROOT=\"$1\"; OUT=\"$2\"; SITE_PRELOAD=(strtok_ts.c); SITE_ENV=()\n"
                "SITE=hangang PRELOAD_CC=\"$3\" IMAGE_WORK=\"$4\" container_build_preload\n"
                "printf 'HANGANG=%s\\n' \"${SITE_ENV[0]}\"\n"
                "SITE=alps; SITE_ENV=(); container_build_preload\n"
                "printf 'ALPS=%s\\n' \"${SITE_ENV[0]}\"\n"
            )
            result = subprocess.run(
                ["bash", "-c", script, "bash", str(source_root), str(root / "run"),
                 str(compiler), str(image)],
                env=env, text=True, capture_output=True, check=True,
            )
            lines = dict(line.split("=", 1) for line in result.stdout.splitlines())
            self.assertTrue(lines["HANGANG"].startswith("LD_PRELOAD=" + str(root / "shared-cache")))
            self.assertNotIn(str(root / "run"), lines["HANGANG"])
            self.assertEqual(lines["ALPS"], "LD_PRELOAD=" + str(root / "run/preload/libstrtok_ts.so"))
            self.assertTrue((root / "run/preload/libstrtok_ts.so").is_file())

    def test_launch_checkpoint_selector_uses_ifgym_path_and_generic_fallback(self):
        launch = LAUNCH_SH.read_text(encoding="utf-8")
        match = re.search(r"(?ms)^nemo_rl_checkpoint_dir\(\) \{.*?^\}", launch)
        self.assertIsNotNone(match)
        selector = match.group(0)
        script = selector + '\nOUT="$1"; RUN="$2"; nemo_rl_checkpoint_dir\n'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generic = subprocess.run(
                ["bash", "-c", script, "bash", str(root), "fixture"],
                text=True, capture_output=True, check=True,
            )
            self.assertEqual(generic.stdout.strip(), str(root / "results/fixture"))
            env = os.environ.copy()
            env["IFGYM_CHECKPOINT_DIR"] = str(root / "checkpoints/final")
            expert_script = (selector + '\nOUT="$1"; RUN="$2"; '
                             'source "$EXPERT_DIR/scripts/launch-env.sh"; nemo_rl_checkpoint_dir\n')
            ifgym = subprocess.run(
                ["bash", "-c", expert_script, "bash", str(root), "fixture"],
                env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(ifgym.stdout.strip(), str(root / "checkpoints/final"))
        self.assertIn('CHECKPOINT_DIR="$(nemo_rl_checkpoint_dir)"', launch)
        self.assertIn('"$(dirname -- "${CHECKPOINT_DIR}")"', launch)
        self.assertIn("checkpointing.checkpoint_dir=${CHECKPOINT_DIR}", launch)
        self.assertIn('echo "Checkpoint directory: ${CHECKPOINT_DIR}"', launch)

    def test_checkpoint_root_and_explicit_dir_leave_rollouts_on_iopsstor(self):
        launch = LAUNCH_SH.read_text()
        checkpoint = re.search(r"(?ms)^nemo_rl_checkpoint_dir\(\) \{.*?^\}", launch).group(0)
        rollout = re.search(r"(?ms)^nemo_rl_rollout_args\(\) \{.*?^\}", launch).group(0)
        shell = checkpoint + '\n' + rollout + '\nRUN=first; OUT=/iopsstor/runs; NEMO_RL_CHECKPOINT_ROOT=/capstor/scratch/checkpoints; NEMO_RL_ROLLOUT_ROOT=/iopsstor/rollouts\nnemo_rl_checkpoint_dir; nemo_rl_rollout_args; echo\nRUN=second; nemo_rl_checkpoint_dir; nemo_rl_rollout_args; echo\nNEMO_RL_CHECKPOINT_DIR=/existing/saved/phase; nemo_rl_checkpoint_dir\n'
        result = subprocess.run(['bash', '-c', shell], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.splitlines(), [
            '/capstor/scratch/checkpoints/first', 'env.rollout_dir=/iopsstor/rollouts/first',
            '/capstor/scratch/checkpoints/second', 'env.rollout_dir=/iopsstor/rollouts/second',
            '/existing/saved/phase'])


if __name__ == "__main__":
    unittest.main()
