"""Run the launcher patch's Bash fragment without a Slurm allocation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

PATCH = Path(__file__).resolve().parents[5] / 'backends/nemo-rl/patches/ray-sub/0003-ray.sub-write-Slurm-context-for-container-driver.patch'


class SlurmContextTests(unittest.TestCase):
    def run_capture(self, *, end_time=None, query_success=True):
        fragment = '\n'.join(line[1:] for line in PATCH.read_text().splitlines()
                             if line.startswith('+') and not line.startswith('+++'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            query = root / 'scontrol'
            query.write_text('#!/bin/bash\n' + ('echo "JobId=123 EndTime=2026-11-14T15:00:00"\n' if query_success else 'exit 1\n'))
            query.chmod(0o755)
            env = dict(os.environ, LOG_DIR=directory, SLURM_JOB_ID='123', TZ='UTC', PATH=f'{directory}:' + os.environ['PATH'])
            env.pop('SLURM_JOB_END_TIME', None)
            if end_time is not None:
                env['SLURM_JOB_END_TIME'] = end_time
            subprocess.run(['bash', '-euo', 'pipefail', '-c', fragment], env=env, check=True)
            return json.loads((root / 'slurm-context.json').read_text())

    def test_numeric_deadline_is_preserved(self):
        self.assertEqual(self.run_capture(end_time='100000'), {'job_id': '123', 'end_time': 100000})

    def test_missing_deadline_is_queried_before_container_start(self):
        result = self.run_capture()
        self.assertEqual(result['job_id'], '123')
        self.assertGreater(result['end_time'], 100000)

    def test_unavailable_deadline_does_not_fail_generic_jobs(self):
        self.assertEqual(self.run_capture(query_success=False), {'job_id': '123', 'end_time': 0})


if __name__ == '__main__':
    unittest.main()
