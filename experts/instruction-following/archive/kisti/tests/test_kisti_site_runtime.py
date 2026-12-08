"""Check that the HANGANG profile forwards its site identity into Pyxis."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


EXPERT = Path(__file__).resolve().parents[3]
HERE = EXPERT / "scripts/runtime"
INFRA = HERE.parents[3]
sys.path.insert(0, str(HERE))

from kisti_runtime import validate_ownership


class KistiSiteRuntimeTests(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(os.environ, {"EXPERT_DIR": str(HERE.parents[1])})
        settings.start()
        self.addCleanup(settings.stop)


    def test_runtime_ownership_preserves_hangang_guard(self):
        with patch.dict(os.environ, {"USER": "fixture-user", "SITE": "hangang"}):
            scratch = Path("/scratch/fixture-user")
            validate_ownership(scratch / "runtime/nemo-rl", scratch / "runtime/projects",
                               scratch, Path("/home01/fixture-user/if-gym"))
            with self.assertRaises(ValueError):
                validate_ownership(scratch / "runtime/nemo-rl", scratch / "runtime/projects",
                                   Path("/iopsstor/scratch/cscs/fixture-user"), Path("/home01/fixture-user/if-gym"))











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
