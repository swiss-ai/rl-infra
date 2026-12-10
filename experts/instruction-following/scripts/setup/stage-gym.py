"""Stage IFGym into NeMo Gym; called by the adjacent stage-gym.sh setup hook."""

import argparse
import json
import os
import shutil
import tomllib
from pathlib import Path


def copy_tree(source: Path, target: Path) -> None:
    ignored = {"__pycache__", ".venv", ".pytest_cache", ".git"}
    for directory, names, files in os.walk(str(source)):
        names[:] = [name for name in names if name not in ignored]
        destination = target / Path(directory).relative_to(source)
        destination.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copy2(str(Path(directory) / name), str(destination / name))


def sync_tree(source: Path, target: Path) -> None:
    """Mirror a source tree into a directory explicitly marked as IFGym-managed."""
    target.mkdir(parents=True, exist_ok=True)
    for child in target.iterdir():
        if child.name == ".ifgym-managed":
            continue
        if child.is_symlink() or not child.is_dir():
            child.unlink()
        else:
            shutil.rmtree(child)
    copy_tree(source, target)


def stage(source: Path, gym: Path) -> None:
    source, gym = source.resolve(), gym.resolve()
    required = [
        source / "Gym/resources_servers/ifgym",
        source / "Gym/responses_api_agents/ifgym_agent",
        source / "ifgym",
        source / "pyproject.toml",
    ]
    gym_layout = [
        gym / "nemo_gym",
        gym / "resources_servers",
        gym / "responses_api_agents",
    ]
    if (
        not all(path.exists() for path in required)
        or not (gym / "pyproject.toml").is_file()
        or not all(path.is_dir() for path in gym_layout)
    ):
        raise ValueError("Expected an IFGym workspace and a NeMo Gym checkout")
    source_project = required[0] / "pyproject.toml"
    source_config = required[0] / "configs/ifgym.yaml"
    checker_dependency = 'ifgym = { path = "../../..", editable = true }'
    if (
        not source_project.is_file()
        or checker_dependency not in source_project.read_text()
    ):
        raise ValueError(
            f"Expected {source_project} to use the workspace checker dependency"
        )
    if (
        not source_config.is_file()
        or "\nifgym_environment_server:" not in source_config.read_text()
    ):
        raise ValueError(
            f"Expected {source_config} to contain the legacy environment-server section"
        )
    targets = [
        gym / "resources_servers/ifgym",
        gym / "responses_api_agents/ifgym_agent",
        gym / "ifgym-checkers",
    ]
    for target in targets:
        if target.is_symlink():
            raise FileExistsError(f"Refusing to stage through a symlink: {target}")
        if target.exists() and not (target / ".ifgym-managed").is_file():
            raise FileExistsError(
                f"Refusing to overwrite an unmanaged directory: {target}"
            )
    for original, target in zip(required[:2], targets[:2]):
        target.mkdir(parents=True, exist_ok=True)
        (target / ".ifgym-managed").touch()
        sync_tree(original, target)
    gym_project = tomllib.loads((gym / "pyproject.toml").read_text())
    if gym_project["project"].get("requires-python") == ">=3.12":
        # Match the Python compatibility adaptation in setup-gym.sh for a prepared checkout.
        for target in targets[:2]:
            project = target / "pyproject.toml"
            content = project.read_text()
            project.write_text(content.replace('requires-python = ">=3.13.14"', 'requires-python = ">=3.12"'))
    checkers = targets[2]
    checkers.mkdir(parents=True, exist_ok=True)
    (checkers / ".ifgym-managed").touch()
    sync_tree(source / "ifgym", checkers / "ifgym")
    shutil.copy2(source / "pyproject.toml", checkers / "pyproject.toml")
    project = targets[0] / "pyproject.toml"
    content = project.read_text()
    if checker_dependency not in content:
        raise ValueError(
            f"Staged server project lost the checker dependency: {project}"
        )
    content = content.replace(
        checker_dependency, 'ifgym = { path = "../../ifgym-checkers", editable = true }'
    )
    project.write_text(content)
    config = targets[0] / "configs/ifgym.yaml"
    content = config.read_text().split("\nifgym_environment_server:", 1)[0] + "\n"
    config.write_text(content)
    print(
        json.dumps(
            {
                "gym": str(gym),
                "ifgym_source": str(source),
                "components": [str(p) for p in targets],
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("gym", type=Path)
    args = parser.parse_args()
    stage(args.source, args.gym)
