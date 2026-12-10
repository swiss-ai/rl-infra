import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "setup/stage-gym.py"
SPEC = importlib.util.spec_from_file_location("stage_ifgym", SCRIPT)
stage_ifgym = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage_ifgym)


def make_fixture(root: Path) -> tuple[Path, Path]:
    source, gym = root / "source", root / "gym"
    server = source / "Gym/resources_servers/ifgym"
    agent = source / "Gym/responses_api_agents/ifgym_agent"
    server.mkdir(parents=True)
    agent.mkdir(parents=True)
    (server / "configs").mkdir()
    (server / "app.py").write_text("server v1")
    (server / "pyproject.toml").write_text(
        '[project]\ndependencies = ["nemo-gym[dev]", "ifgym"]\n'
        "[tool.uv.sources]\n"
        'ifgym = { path = "../../..", editable = true }\n'
    )
    (server / "configs/ifgym.yaml").write_text(
        "ifgym_resources_server: {}\nifgym_agent: {}\nifgym_environment_server: {}\n"
    )
    (agent / "app.py").write_text("agent")
    (agent / "pyproject.toml").write_text("[project]\n")
    (source / "ifgym").mkdir()
    (source / "ifgym/__init__.py").write_text("checker")
    (source / "pyproject.toml").write_text("[project]\nname='ifgym'\n")
    (gym / "nemo_gym").mkdir(parents=True)
    (gym / "pyproject.toml").write_text("[project]\n")
    (gym / "resources_servers").mkdir()
    (gym / "responses_api_agents").mkdir()
    return source, gym


def test_stage_mirrors_managed_files_and_resolves_editable_checker_path(tmp_path):
    source, gym = make_fixture(tmp_path)
    stage_ifgym.stage(source, gym)

    staged_server = gym / "resources_servers/ifgym"
    staged_checker = gym / "ifgym-checkers"
    assert (staged_server / "app.py").read_text() == "server v1"
    assert (
        'path = "../../ifgym-checkers", editable = true'
        in (staged_server / "pyproject.toml").read_text()
    )
    assert (
        staged_server / "../../ifgym-checkers"
    ).resolve() == staged_checker.resolve()
    assert (staged_checker / "pyproject.toml").is_file()
    assert (staged_checker / "ifgym/__init__.py").read_text() == "checker"
    assert (
        "ifgym_environment_server:"
        not in (staged_server / "configs/ifgym.yaml").read_text()
    )
    assert (gym / "responses_api_agents/ifgym_agent/app.py").is_file()

    # Re-running updates changed files and removes files deleted from the source.
    (staged_server / "stale.py").write_text("old")
    (source / "Gym/resources_servers/ifgym/app.py").write_text("server v2")
    stage_ifgym.stage(source, gym)
    assert (staged_server / "app.py").read_text() == "server v2"
    assert not (staged_server / "stale.py").exists()


def test_stage_refuses_unmanaged_targets_before_modifying_anything(tmp_path):
    source, gym = make_fixture(tmp_path)
    unmanaged = gym / "resources_servers/ifgym"
    unmanaged.mkdir(parents=True)
    (unmanaged / "keep.txt").write_text("user data")

    with pytest.raises(FileExistsError, match="unmanaged"):
        stage_ifgym.stage(source, gym)

    assert (unmanaged / "keep.txt").read_text() == "user data"
    assert not (gym / "responses_api_agents/ifgym_agent").exists()


@pytest.mark.parametrize("runtime_requirement", [">=3.12", ">=3.13.14"])
def test_stage_preserves_the_prepared_gym_python_compatibility(tmp_path, runtime_requirement):
    source, gym = make_fixture(tmp_path)
    (gym / "pyproject.toml").write_text(f'[project]\nrequires-python = "{runtime_requirement}"\n')
    for component in ("resources_servers/ifgym", "responses_api_agents/ifgym_agent"):
        project = source / "Gym" / component / "pyproject.toml"
        project.write_text(project.read_text().replace("[project]", '[project]\nrequires-python = ">=3.13.14"'))

    stage_ifgym.stage(source, gym)

    for component in ("resources_servers/ifgym", "responses_api_agents/ifgym_agent"):
        assert f'requires-python = "{runtime_requirement}"' in (gym / component / "pyproject.toml").read_text()
        assert 'requires-python = ">=3.13.14"' in (source / "Gym" / component / "pyproject.toml").read_text()


def test_stage_rejects_changed_dependency_layout_before_staging(tmp_path):
    source, gym = make_fixture(tmp_path)
    project = source / "Gym/resources_servers/ifgym/pyproject.toml"
    project.write_text(project.read_text().replace("../../..", "../.."))

    with pytest.raises(ValueError, match="workspace checker dependency"):
        stage_ifgym.stage(source, gym)

    assert not (gym / "resources_servers/ifgym").exists()
