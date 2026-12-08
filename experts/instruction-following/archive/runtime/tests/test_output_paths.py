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
