"""Hard rule 7: secrets come from the environment only, never from Git or the settings file."""

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, SecretStr

from maintidoc.config import DEFAULT_SETTINGS_PATH, REPO_ROOT, SECRET_NAMES, Settings

SECRET_KEY_HINTS = re.compile(r"password|passwd|secret|api_key|apikey|private_key", re.IGNORECASE)


def all_keys(node: Any) -> list[str]:
    if isinstance(node, dict):
        return [str(k) for k in node] + [k for v in node.values() for k in all_keys(v)]
    if isinstance(node, list):
        return [k for v in node for k in all_keys(v)]
    return []


def secret_fields(model: type[BaseModel]) -> list[str]:
    found = []
    for name, field in model.model_fields.items():
        annotation = field.annotation
        if annotation is SecretStr:
            found.append(name)
        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            found += [f"{name}.{sub}" for sub in secret_fields(annotation)]
    return found


def test_settings_file_holds_no_secret_keys() -> None:
    keys = all_keys(yaml.safe_load(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8")))
    assert not [k for k in keys if SECRET_KEY_HINTS.search(k)]
    assert not {k.upper() for k in keys} & SECRET_NAMES


def test_settings_model_has_no_secret_fields() -> None:
    assert secret_fields(Settings) == []


def test_env_example_lists_every_secret_with_a_placeholder() -> None:
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    values = dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))
    for name in SECRET_NAMES:
        assert name in values, f"{name} missing from .env.example"
        assert values[name].startswith("change-me"), f"{name} must have a placeholder value"


def test_dotenv_is_gitignored() -> None:
    ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored and "!.env.example" in ignored


def test_git_tracks_no_env_file_except_the_example() -> None:
    git = shutil.which("git")
    if git is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(  # noqa: S603 (fixed arguments, no user input)
        [git, "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    env_files = [p for p in tracked if Path(p).name.startswith(".env")]
    assert env_files in ([], [".env.example"])
