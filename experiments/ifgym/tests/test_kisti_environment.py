"""CPU-only lifecycle checks for the reusable Gym server environment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import kisti_environment as environment


class KistiEnvironmentTests(unittest.TestCase):
    def test_native_judge_requirements_participate_in_source_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            gym = Path(tmp)
            manifests = (
                "pyproject.toml",
                "uv.lock",
                "ifgym-checkers/pyproject.toml",
                "resources_servers/ifgym/pyproject.toml",
                "responses_api_agents/ifgym_agent/pyproject.toml",
                "responses_api_models/vllm_model/pyproject.toml",
                "responses_api_models/openai_model/requirements.txt",
            )
            for relative in manifests:
                path = gym / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n", encoding="utf-8")
            requirements = gym / "responses_api_models/openai_model/requirements.txt"
            with patch.object(environment, "_run", return_value="fixture-commit"):
                first = environment._source_info(gym)
                requirements.write_text("updated fixture\n", encoding="utf-8")
                second = environment._source_info(gym)
            key = "responses_api_models/openai_model/requirements.txt"
            expected = hashlib.sha256(b"fixture\n").hexdigest()
            self.assertEqual(first["manifest_sha256"][key], expected)
            self.assertNotEqual(first["manifest_sha256"][key], second["manifest_sha256"][key])

    def test_same_dependencies_reuse_across_datasets_but_new_image_changes_key(self):
        image = {'path': '/image.sqsh', 'size': 100, 'mtime_ns': 20}
        first = {'run_id': 'debug', 'dataset_root': '/rl-debug',
                 'runtime_bindings': {'container_identity': image}}
        second = {'run_id': 'debug3k', 'dataset_root': '/rl-debug-3k',
                  'runtime_bindings': {'container_identity': dict(image)}}
        with patch.object(environment.sys, 'version_info', (3, 12, 3)), \
             patch.object(environment, '_run', return_value='uv fixture'), \
             patch.object(environment, '_source_info', return_value={'commit': 'same'}), \
             patch.dict(os.environ, {'UV_INDEX_URL': 'https://user:private-token@index.example/simple'}, clear=True):
            a = environment._fingerprint(first, Path('/Gym'), ['ray==2'], 'uv')
            b = environment._fingerprint(second, Path('/Gym'), ['ray==2'], 'uv')
            self.assertEqual(environment._identity_key(a), environment._identity_key(b))
            self.assertNotIn('private-token', json.dumps(a))
            second['runtime_bindings']['container_identity']['size'] = 101
            c = environment._fingerprint(second, Path('/Gym'), ['ray==2'], 'uv')
            self.assertNotEqual(environment._identity_key(a), environment._identity_key(c))

    def test_runtime_overlay_and_pythonpath_participate_in_cache_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            overlay_a, overlay_b = base / "overlay-a", base / "overlay-b"
            overlay_a.mkdir()
            overlay_b.mkdir()
            stamp_a, stamp_b = overlay_a / ".complete", overlay_b / ".complete"
            stamp_a.write_text("deps-v1\n")
            stamp_b.write_text("deps-v1\n")
            plan = {"runtime_bindings": {"container_identity": {"path": "/image", "size": 1, "mtime_ns": 1}}}
            with patch.object(environment.sys, "version_info", (3, 12, 3)), \
                 patch.object(environment, "_run", return_value="uv fixture"), \
                 patch.object(environment, "_source_info", return_value={"commit": "same"}), \
                 patch.dict(os.environ, {"PYDEPS": str(overlay_a), "PYTHONPATH": "/workspace/native"}, clear=True):
                first = environment._fingerprint(plan, Path("/Gym"), ["ray==2"], "uv")
                stable = environment._fingerprint(plan, Path("/Gym"), ["ray==2"], "uv")
                self.assertEqual(environment._identity_key(first), environment._identity_key(stable))
                self.assertEqual(first["runtime_overlay"]["path"], str(overlay_a.resolve()))
                os.environ["PYDEPS"] = str(overlay_b)
                other_overlay = environment._fingerprint(plan, Path("/Gym"), ["ray==2"], "uv")
                self.assertNotEqual(environment._identity_key(first), environment._identity_key(other_overlay))
                os.environ["PYDEPS"] = str(overlay_a)
                stamp_a.write_text("deps-v2\n")
                other_stamp = environment._fingerprint(plan, Path("/Gym"), ["ray==2"], "uv")
                self.assertNotEqual(environment._identity_key(first), environment._identity_key(other_stamp))
                stamp_a.write_text("deps-v1\n")
                os.environ["PYTHONPATH"] = "/workspace/native:/workspace/extra"
                other_pythonpath = environment._fingerprint(plan, Path("/Gym"), ["ray==2"], "uv")
                self.assertNotEqual(environment._identity_key(first), environment._identity_key(other_pythonpath))

    def test_runtime_overlay_requires_nonempty_completion_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / "overlay"
            overlay.mkdir()
            with patch.object(environment.sys, "version_info", (3, 12, 3)), \
                 patch.object(environment, "_run", return_value="uv fixture"), \
                 patch.object(environment, "_source_info", return_value={"commit": "same"}), \
                 patch.dict(os.environ, {"PYDEPS": str(overlay)}, clear=True):
                with self.assertRaisesRegex(ValueError, "overlay is incomplete"):
                    environment._fingerprint({"runtime_bindings": {"container_identity": {"path": "/image", "size": 1, "mtime_ns": 1}}}, Path("/Gym"), ["ray==2"], "uv")
                (overlay / ".complete").write_text("  \n")
                with self.assertRaisesRegex(ValueError, "empty completion stamp"):
                    environment._fingerprint({"runtime_bindings": {"container_identity": {"path": "/image", "size": 1, "mtime_ns": 1}}}, Path("/Gym"), ["ray==2"], "uv")

    def test_valid_ready_environment_runs_checks_without_installs_or_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'bin').mkdir()
            (root / 'bin/python').write_text('fixture')
            (root / 'bin/activate').write_text('fixture')
            fingerprint = {'fixture': 'stable'}
            manifest = root / environment.MANIFEST_NAME
            manifest.write_text(json.dumps({'state': 'ready', 'fingerprint': fingerprint,
                                            'installed_distributions': ['fixture==1']}))
            (root / environment.READY_MARKER).write_text('ready\n')
            environment._create_aliases(root)
            original = manifest.read_bytes()
            with patch.object(environment, '_run', return_value='') as run, \
                 patch.object(environment, '_installed_distributions', return_value=['fixture==1']):
                environment._validate_ready(root, fingerprint, uv='uv', gym=root)
            self.assertEqual(manifest.read_bytes(), original)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args_list[0].args[0][1:3], ['pip', 'check'])
            self.assertFalse(any('install' in call.args[0] for call in run.call_args_list))

    def test_probe_imports_all_service_apps_without_starting_a_webserver(self):
        self.assertIn("os.environ['IS_NEMO_GYM_FASTAPI_WORKER'] = '0'", environment._IMPORT_PROBE)
        self.assertIn("os.environ.pop('IS_NEMO_GYM_FASTAPI_ENTRYPOINT', None)", environment._IMPORT_PROBE)
        for module in (
            "resources_servers.ifgym.app",
            "responses_api_agents.ifgym_agent.app",
            "responses_api_models.vllm_model.app",
        ):
            self.assertIn(f"import {module}", environment._IMPORT_PROBE)

    def _gym_tree(self, root: Path) -> Path:
        for group, name in environment.SERVERS:
            server = root / group / name
            server.mkdir(parents=True)
            (server / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")
        return root

    def test_helper_requires_validated_gpu_job_flag_without_slurm_id(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "validated HANGANG GPU job"):
                environment.prepare_reusable_gym_environment({}, "/does/not/matter")

    def test_helper_accepts_hangang_apertus_and_chonk_gpu_plans(self):
        with patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}, clear=True):
            for model in ("apertus8b", "chonk-9n", "chonk-12n"):
                with self.subTest(model=model):
                    plan = {"site": "hangang", "model": model, "nodes": 12,
                            "gpus_per_node": 4, "runtime_bindings": {}}
                    # Reaching this later validation proves the model/site and
                    # validated-allocation gates accepted the plan.
                    with self.assertRaisesRegex(ValueError, "training config is missing"):
                        environment.prepare_reusable_gym_environment(plan, "/missing/config.yaml")

    def test_chonk_reusable_environment_still_requires_gpu_allocation(self):
        plan = {"site": "hangang", "model": "chonk-12n", "nodes": 0,
                "gpus_per_node": 4, "runtime_bindings": {}}
        with patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "validated GPU allocation"):
                environment.prepare_reusable_gym_environment(plan, "/missing/config.yaml")

    def test_partial_build_is_repaired_in_place_and_aliases_are_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            gym = self._gym_tree(base / "Gym")
            root = base / "cache" / "shared-key"
            root.mkdir(parents=True)
            fingerprint = {"schema": 1, "fixture": "same-inputs"}
            (root / environment.MANIFEST_NAME).write_text(
                json.dumps({"state": "building", "fingerprint": fingerprint}), encoding="utf-8"
            )
            (root / "partial-install-state").write_text("keep during repair", encoding="utf-8")
            commands = []

            def run(command, **kwargs):
                commands.append(command)
                return ""

            with patch.object(environment, "_run", side_effect=run), patch.object(
                environment, "_installed_distributions", return_value=["nemo-gym==0.0.fixture"]
            ):
                environment._build(root, fingerprint, gym, ["ray[default]==2.0"], "uv")
                environment._create_aliases(root)

            self.assertTrue((root / "partial-install-state").is_file())
            self.assertIn("--allow-existing", commands[0])
            install = next(command for command in commands if len(command) > 1 and command[1:3] == ["pip", "install"])
            self.assertEqual(sum(install[index] == "-e" for index in range(len(install))), 3)
            self.assertEqual(json.loads((root / environment.MANIFEST_NAME).read_text())["state"], "ready")
            self.assertTrue((root / environment.READY_MARKER).is_file())
            for alias in environment._alias_paths(root):
                self.assertTrue(alias.is_symlink())
                self.assertEqual(alias.resolve(), root.resolve())
            native_judge_venv = root / "responses_api_models/openai_model/.venv"
            self.assertIn(native_judge_venv, environment._alias_paths(root))
            self.assertTrue(native_judge_venv.is_symlink())

    def test_invalid_ready_root_fails_closed_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / environment.MANIFEST_NAME
            original = json.dumps({"state": "ready", "fingerprint": {"old": True}})
            manifest.write_text(original, encoding="utf-8")
            marker = root / environment.READY_MARKER
            marker.write_text("ready\n", encoding="ascii")
            with patch.object(environment, "_run") as run:
                with self.assertRaisesRegex(RuntimeError, "refusing to mutate"):
                    environment._validate_ready(root, {"new": True}, uv="uv", gym=root)
            run.assert_not_called()
            self.assertEqual(manifest.read_text(encoding="utf-8"), original)
            self.assertEqual(marker.read_text(encoding="ascii"), "ready\n")

    def test_lock_wait_is_bounded(self):
        class FakeLock:
            def fileno(self):
                return 1

        with patch.object(environment.fcntl, "flock", side_effect=BlockingIOError), \
             patch.object(environment.time, "monotonic", side_effect=[10.0, 10.1]), \
             patch.object(environment.time, "sleep") as sleep:
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                environment._lock_exclusive(FakeLock(), timeout=0)
        sleep.assert_not_called()

    def test_safe_failure_reports_quota_without_echoing_private_output(self):
        output = "Disk quota exceeded while writing https://user:secret@example.invalid/private"
        error = subprocess.CalledProcessError(1, ["uv", "pip", "install"], output=output)
        with patch.object(environment.subprocess, "run", side_effect=error):
            with self.assertRaises(RuntimeError) as raised:
                environment._run(["/usr/bin/uv", "pip", "install", "private requirement"])
        message = str(raised.exception)
        self.assertIn("Disk quota exceeded", message)
        self.assertNotIn("secret", message)
        self.assertNotIn("example.invalid", message)


if __name__ == "__main__":
    unittest.main()
