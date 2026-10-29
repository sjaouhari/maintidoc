"""Versioned prompts (prompts/<id>_<version>.yaml) and the registry that serves them.

A released version is never edited: a new `_v2` file is created and selected in the settings.
`prompts/versions.lock.json` records the SHA-256 of every released file; a test fails if a
released file changes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from maintidoc.config import REPO_ROOT, PromptSettings

PROMPTS_DIR = REPO_ROOT / "prompts"
LOCK_FILE = PROMPTS_DIR / "versions.lock.json"
PROMPT_IDS = (
    "visual_analysis",
    "answer",
    "evidence_check",
    "ticket_draft",
    "tool_selection",
    "figure_description",
)
CRLF, LF = bytes([13, 10]), bytes([10])


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    version: str
    system: str
    user_template: str
    output_schema: str
    max_new_tokens: int

    def render(self, **values: str) -> str:
        return self.user_template.format(**values)


def prompt_path(prompt_id: str, version: str, directory: Path = PROMPTS_DIR) -> Path:
    return directory / f"{prompt_id}_{version}.yaml"


def file_sha256(path: Path) -> str:
    """Hash of the text with LF line endings: the same on a Windows or a Linux checkout."""
    return hashlib.sha256(path.read_bytes().replace(CRLF, LF)).hexdigest()


@lru_cache(maxsize=32)
def load_prompt(prompt_id: str, version: str, directory: Path = PROMPTS_DIR) -> PromptTemplate:
    path = prompt_path(prompt_id, version, directory)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    template = PromptTemplate(
        id=str(data["id"]),
        version=str(data["version"]),
        system=str(data["system"]),
        user_template=str(data["user_template"]),
        output_schema=str(data["output_schema"]),
        max_new_tokens=int(data["max_new_tokens"]),
    )
    if (template.id, template.version) != (prompt_id, version):
        raise ValueError(f"{path.name} declares {template.id}_{template.version}")
    return template


class PromptRegistry:
    """Returns (prompt, version) for each prompt id, using the versions chosen in the settings."""

    def __init__(self, settings: PromptSettings, directory: Path = PROMPTS_DIR) -> None:
        self.versions = {prompt_id: getattr(settings, prompt_id) for prompt_id in PROMPT_IDS}
        self.directory = directory
        lock = json.loads((directory / LOCK_FILE.name).read_text(encoding="utf-8"))
        for prompt_id, version in self.versions.items():
            path = prompt_path(prompt_id, version, directory)
            if lock.get(path.name) != file_sha256(path):
                raise ValueError(
                    f"{path.name} is not a released version (missing or changed in the lock)"
                )

    def get(self, prompt_id: str) -> tuple[PromptTemplate, str]:
        version = self.versions[prompt_id]
        return load_prompt(prompt_id, version, self.directory), version
