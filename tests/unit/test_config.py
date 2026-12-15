"""Tests for the settings loader (maintidoc.config)."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from maintidoc.config import (
    DEFAULT_SETTINGS_PATH,
    MissingSecretError,
    get_secret,
    load_settings,
)


def write_settings(tmp_path: Path, patch: dict[str, dict[str, Any]]) -> Path:
    """Copy the real settings file with some sections patched."""
    raw = yaml.safe_load(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    for section, values in patch.items():
        raw[section].update(values)
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def test_default_settings_load() -> None:
    s = load_settings(environ={})
    assert s.embedder == "bge"
    assert s.vlm.backend == "mock"
    assert s.security.log_content is False
    assert (s.budgets.max_mcp_calls, s.budgets.max_model_calls, s.budgets.max_processing_s) == (
        3,
        6,
        60,
    )
    assert s.retrieval.rrf_k == 60


def test_hugging_face_models_have_pinned_revisions_and_licenses() -> None:
    models = load_settings(environ={}).models
    for name in (
        "text_embedder",
        "clip_image",
        "clip_text",
        "reranker_base",
        "vlm",
        "vlm_fallback",
    ):
        ref = getattr(models, name)
        assert re.fullmatch(r"[0-9a-f]{40}", ref.revision), name
        assert ref.license, name


def test_env_overrides_are_applied() -> None:
    env = {
        "VLM_BACKEND": "remote",
        "VLM_REMOTE_URL": "https://vlm.example/v1",
        "EMBEDDER": "fake",
        "RERANKER": "none",
        "LOG_CONTENT": "true",
    }
    s = load_settings(environ=env)
    assert (s.vlm.backend, s.vlm.remote_base_url, s.embedder) == (
        "remote",
        "https://vlm.example/v1",
        "fake",
    )
    assert s.retrieval.reranker == "none"
    assert s.security.log_content is True


def test_the_request_quota_can_be_raised_for_the_evaluation_but_stays_positive() -> None:
    assert load_settings(environ={"USER_REQUESTS_PER_HOUR": "500"}).budgets == load_settings(
        environ={}
    ).budgets.model_copy(update={"user_requests_per_hour": 500})
    with pytest.raises(ValidationError):
        load_settings(environ={"USER_REQUESTS_PER_HOUR": "0"})


def test_invalid_override_is_rejected() -> None:
    with pytest.raises(ValidationError):
        load_settings(environ={"VLM_BACKEND": "gpt"})


def test_remote_backend_needs_a_url() -> None:
    with pytest.raises(ValidationError, match="remote_base_url"):
        load_settings(environ={"VLM_BACKEND": "remote"})


def test_settings_path_can_come_from_env(tmp_path: Path) -> None:
    path = write_settings(tmp_path, {"corpus": {"seed": 7}})
    assert load_settings(environ={"MAINTIDOC_SETTINGS": str(path)}).corpus.seed == 7


@pytest.mark.parametrize(
    "patch",
    [
        {"budgets": {"max_mcp_calls": 4}},
        {"budgets": {"max_model_calls": 7}},
        {"budgets": {"max_processing_s": 61}},
        {"vlm": {"max_images_per_call": 4}},
        {"vlm": {"max_image_side_px": 2048}},
        {"vlm": {"max_upload_bytes": 6 * 1024 * 1024}},
        {"vlm": {"allowed_image_formats": ["PNG", "GIF"]}},
        {"security": {"approval_token_ttl_s": 3600}},
    ],
)
def test_settings_cannot_loosen_the_specified_limits(tmp_path: Path, patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        load_settings(write_settings(tmp_path, patch), environ={})


def test_finetuned_reranker_requires_a_model() -> None:
    with pytest.raises(ValidationError, match="reranker_finetuned"):
        load_settings(environ={"RERANKER": "finetuned"})


def test_research_license_model_is_refused(tmp_path: Path) -> None:
    patch = {
        "models": {
            "vlm_fallback": {
                "id": "Qwen/Qwen2.5-VL-3B-Instruct",
                "revision": "a" * 40,
                "license": "qwen-research",
            }
        }
    }
    with pytest.raises(ValidationError, match="research-only"):
        load_settings(write_settings(tmp_path, patch), environ={})


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_settings(write_settings(tmp_path, {"vlm": {"max_imgs": 3}}), environ={})


def test_get_secret() -> None:
    secret = get_secret("JWT_SECRET", environ={"JWT_SECRET": "s3cr3t-value"})
    assert secret.get_secret_value() == "s3cr3t-value"
    assert "s3cr3t-value" not in repr(secret) and "s3cr3t-value" not in str(secret)
    with pytest.raises(MissingSecretError, match="JWT_SECRET"):
        get_secret("JWT_SECRET", environ={})
    with pytest.raises(KeyError):
        get_secret("HOME", environ={"HOME": "/root"})
