"""Check that the HANGANG profile forwards its site identity into Pyxis."""
from pathlib import Path
import subprocess
import unittest


HERE = Path(__file__).resolve().parents[1]
INFRA = HERE.parents[1]


class KistiSiteRuntimeTests(unittest.TestCase):
    def test_pyxis_container_environment_includes_hangang_site(self):
        command = f'''
export SITE=hangang APERTUS2_DIR="{INFRA}/backends/nemo-rl/apertus2" OUT=/tmp/ifgym-pyxis-env-check
source "{INFRA}/sites/load.sh"
rl_infra_load "$APERTUS2_DIR/env"
SITE_PRELOAD=()
source "$APERTUS2_DIR/../container.sh"
container_pyxis_env
printf '%s\\n%s\\n' "$SITE" "$PYXIS_EXTRA_ARGS"
'''
        result = subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True)
        site, flags = result.stdout.splitlines()
        self.assertEqual(site, "hangang")
        self.assertRegex(flags, r"--container-env=[^ ]*(?:^|,)SITE(?:,|$)")


if __name__ == "__main__":
    unittest.main()
