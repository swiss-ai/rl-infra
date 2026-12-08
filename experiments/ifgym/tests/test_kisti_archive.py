"""KISTI archive worker checks using local rsync and a fake Slurm submitter."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from training import submit_archive, submit_next
from workflow import TRANSFER


SCRIPT = TRANSFER / "transfer-kisti.sh"


class KistiArchiveTests(unittest.TestCase):
    def setUp(self):
        if not shutil.which("rsync"):
            self.skipTest("GNU rsync is required")
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.scratch = self.root / "scratch" / "tester"
        self.archive = self.root / "appsdata" / "tester" / "ifgym" / "runs"
        self.run = self.scratch / "ifgym" / "runs" / "fixture-run"
        self.checkpoint = self.run / "checkpoints" / "step_10"
        (self.checkpoint / "policy" / "weights").mkdir(parents=True)
        (self.checkpoint / "policy" / "optimizer").mkdir()
        (self.checkpoint / "policy" / "weights" / "model.bin").write_bytes(b"weights\x00" * 1024)
        (self.checkpoint / "policy" / "optimizer" / "state.bin").write_bytes(b"optimizer\x00" * 512)
        (self.checkpoint / "training_info.json").write_text('{"total_steps": 10}\n')
        (self.checkpoint / "train_dataloader.pt").write_bytes(b"loader state")
        (self.run / "logs").mkdir()
        (self.run / "logs" / "run.log").write_text("finished\n")
        (self.run / "plan.json").write_text(json.dumps({"run_id": "fixture-run", "run_dir": str(self.run)}, indent=2))
        (self.run / "complete.json").write_text(json.dumps({"checkpoint": str(self.checkpoint)}, indent=2))
        self.env = os.environ.copy()
        self.env.update(USER="tester", IFGYM_SCRATCH_ROOT=str(self.scratch),
                        IFGYM_ARCHIVE_ROOT=str(self.archive))
        self.fakebin = self.root / "bin"
        self.fakebin.mkdir()
        lfs = self.fakebin / "lfs"
        lfs.write_text("#!/bin/sh\necho 'lustre 100000 999999999 999999999 0'\n")
        lfs.chmod(0o755)
        self.env["PATH"] = f"{self.fakebin}:{self.env['PATH']}"

    def tearDown(self):
        self.temp.cleanup()

    def run_script(self, *args, check=True):
        return subprocess.run([str(SCRIPT), *map(str, args)], env=self.env, universal_newlines=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=check)

    def test_run_local_stage_out_and_restore_use_verified_manifest(self):
        destination = self.archive / self.run.name
        result = self.run_script("stage-out", self.run, destination, "--run-local")
        self.assertIn("Archive preflight", result.stdout)
        self.assertTrue((destination / "ARCHIVE_COMPLETE.json").is_file())
        self.assertEqual((destination / "logs/run.log").read_text(), "finished\n")
        (destination / "logs/run.log").write_text("corrupt\n")
        checked = subprocess.run(["bash", "-c", "cd \"$1\" && sha256sum -c ARCHIVE_MANIFEST.sha256", "_", str(destination)],
                                 universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertNotEqual(checked.returncode, 0)
        (destination / "logs/run.log").write_text("finished\n")
        shutil.move(str(self.run), str(self.root / "completed-source"))
        restore = self.scratch / "ifgym" / "runs" / self.run.name
        self.run_script("stage-in", destination, restore, "--run-local")
        self.assertEqual((restore / "checkpoints/step_10/policy/optimizer/state.bin").read_bytes(),
                         b"optimizer\x00" * 512)
        self.assertTrue((restore / "STAGE_IN_COMPLETE").is_file())

    def test_sbatch_default_gpu_resources_and_explicit_cpu_override(self):
        capture = self.root / "sbatch-args"
        fake = self.fakebin / "sbatch"
        fake.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > '{capture}'\necho 'Submitted batch job 789'\n")
        fake.chmod(0o755)
        destination = self.archive / self.run.name
        result = self.run_script("stage-out", self.run, destination, "--dependency", "afterok:123")
        self.assertIn("exclusive 4-GPU node", result.stderr)
        args = capture.read_text().splitlines()
        self.assertIn("--partition=intTest", args)
        self.assertIn("--gres=gpu:4", args)
        self.assertIn("--exclusive", args)
        self.assertIn("--propagate=NONE", args)
        self.assertIn("--comment=field=nlp;appl=pytorch", args)
        self.assertIn("--dependency=afterok:123", args)
        capture.unlink()
        self.run_script("stage-out", self.run, destination, "--partition", "confirmed_cpu", "--cpu-only")
        args = capture.read_text().splitlines()
        self.assertIn("--partition=confirmed_cpu", args)
        self.assertNotIn("--gres=gpu:4", args)

    def test_partition_alone_never_suppresses_gpu_request(self):
        result = self.run_script("stage-out", self.run, self.archive / self.run.name,
                                 "--partition", "intTest", "--dry-run")
        self.assertIn("--gres=gpu:4", result.stdout)
        invalid = self.run_script("stage-out", self.run, self.archive / self.run.name,
                                  "--cpu-only", check=False)
        self.assertNotEqual(invalid.returncode, 0)

    def test_legacy_hangang_binding_records_resume_without_submitting(self):
        plan = {
            "run_id": "fixture-run", "run_dir": str(self.run), "model": "chonk-9n",
            "nodes": 9, "partition": "intTest", "account": "in0138", "job_time": "01:00:00",
            "checkpoint_deadline": "2026-11-16T00:00:00",
            "wandb_project": "fixture", "wandb_entity": "entity", "max_total_sequence_length": 32768,
            "phases": [],
            "runtime_bindings": {
                "site": "hangang", "chonk_model_dir": "/scratch/tester/models/chonk",
                "prepared_checkout": "/scratch/tester/projects/nemo-rl",
                "nemo_rl_dir": "/scratch/tester/projects/nemo-rl",
                "gym_venv_dir": "/scratch/tester/venvs/gym", "wandb_key_file": "/home01/tester/.wandb",
                "scratch": "/scratch/tester", "projects_dir": "/scratch/tester/projects",
                "edf_name": "nemo-rl-ifgym-chonk-rollouts",
            },
        }
        result = subprocess.CompletedProcess([], 0, stdout="Submitted batch job 456\n", stderr="")
        with patch.dict(os.environ, {}, clear=True), patch("training.subprocess.run", return_value=result) as submit:
            submit_next(plan, "/scratch/tester/config.yaml", 2, "multi", "123")
        submit.assert_not_called()
        receipt = json.loads((self.run / "submissions/after-123.json").read_text())
        self.assertEqual(receipt["status"], "manual_resume_required")
        self.assertEqual(receipt["resume_settings"]["RUN_NAME"], "fixture-run")

    def test_hangang_archive_uses_saved_transfer_script_and_account(self):
        plan = {"site": "hangang", "run_id": "fixture-run", "run_dir": str(self.run),
                "archive_root": str(self.archive), "account": "in0138",
                "transfer_script": str(HERE / "transfer-kisti.sh"),
                "runtime_bindings": {"scratch": str(self.scratch)}}
        result = subprocess.CompletedProcess([], 0, stdout="Submitted batch job 987\n", stderr="")
        with patch("training.subprocess.run", return_value=result) as submit:
            submit_archive(plan, "123")
        command = submit.call_args.args[0]
        self.assertEqual(command[0], str(SCRIPT))
        self.assertEqual(command[-2:], ["--account", "in0138"])
        self.assertIn("afterok:123", command)
        self.assertEqual(submit.call_args.kwargs["env"]["IFGYM_SCRATCH_ROOT"], str(self.scratch))
        self.assertEqual(submit.call_args.kwargs["env"]["IFGYM_ARCHIVE_ROOT"], str(self.archive))

    def test_hangang_archive_preserves_custom_saved_transfer_script(self):
        custom_script = self.root / "custom-transfer.sh"
        plan = {"site": "hangang", "run_id": "fixture-run", "run_dir": str(self.run),
                "archive_root": str(self.archive), "account": "in0138",
                "transfer_script": str(custom_script),
                "runtime_bindings": {"scratch": str(self.scratch)}}
        result = subprocess.CompletedProcess([], 0, stdout="Submitted batch job 987\n", stderr="")
        with patch("training.subprocess.run", return_value=result) as submit:
            submit_archive(plan, "123")
        self.assertEqual(submit.call_args.args[0][0], str(custom_script))

    def test_hangang_archive_waits_for_separate_approval(self):
        plan = {"site": "hangang", "run_id": "fixture-run", "run_dir": str(self.run),
                "archive_root": str(self.archive), "account": "in0138",
                "archive_requires_approval": True, "allow_unarchived": True,
                "archive_status": "unarchived"}
        with patch("training.subprocess.run") as submit:
            submit_archive(plan, "123")
        submit.assert_not_called()
        receipt = json.loads((self.run / "submissions/archive.json").read_text())
        self.assertEqual(receipt["status"], "unarchived")


if __name__ == "__main__":
    unittest.main()
