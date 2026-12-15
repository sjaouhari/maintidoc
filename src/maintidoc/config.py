"""Settings loader.

Settings come from `configs/settings.yaml`, validated by the Pydantic models below. A short
allowlist of environment variables can override a few values (ENV_OVERRIDES). Secrets never live
in the YAML file: they are read from the environment when needed, with `get_secret()`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = REPO_ROOT / "configs" / "settings.yaml"
SETTINGS_PATH_ENV = "MAINTIDOC_SETTINGS"

# The only settings that can be changed from the environment: env var -> path in the YAML tree.
ENV_OVERRIDES: dict[str, tuple[str, ...]] = {
    "EMBEDDER": ("embedder",),
    "VLM_BACKEND": ("vlm", "backend"),
    "VLM_REMOTE_URL": ("vlm", "remote_base_url"),
    "VLM_REMOTE_MODEL": ("vlm", "remote_model_name"),
    "RERANKER": ("retrieval", "reranker"),
    "LOG_CONTENT": ("security", "log_content"),
    "POSTGRES_HOST": ("services", "postgres_host"),
    "MINIO_ENDPOINT": ("services", "minio_endpoint"),
    "API_URL": ("api", "base_url"),
    "MCP_URL": ("services", "mcp_url"),
    # Raised only for the scenario evaluation (~150 questions in a row, docs/livrables).
    "USER_REQUESTS_PER_HOUR": ("budgets", "user_requests_per_hour"),
}

# Secrets are only ever read from the environment (DECISIONS D-012).
SECRET_NAMES = frozenset(
    {
        "JWT_SECRET",
        "APPROVAL_SECRET",
        "CHECKPOINT_SECRET",
        "USER_HASH_SALT",
        "POSTGRES_PASSWORD",
        "MINIO_ROOT_USER",
        "MINIO_ROOT_PASSWORD",
        "VLM_API_KEY",
        "DEMO_PASSWORD",
        "BOT_API_KEY",  # the Telegram bot's key to the bot endpoints of the API (V4)
        "TELEGRAM_BOT_TOKEN",  # from BotFather, read by the bot service only
    }
)

# Models that must never be configured: research-only license (DECISIONS D-004).
FORBIDDEN_MODEL_IDS = frozenset({"Qwen/Qwen2.5-VL-3B-Instruct"})


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelRef(_Section):
    id: str = Field(min_length=3)
    revision: str = Field(min_length=7)
    license: str = Field(min_length=2)


class ModelsSettings(_Section):
    text_embedder: ModelRef
    clip_image: ModelRef
    clip_text: ModelRef
    reranker_base: ModelRef
    reranker_finetuned: ModelRef | None = None
    vlm: ModelRef
    vlm_fallback: ModelRef

    @model_validator(mode="after")
    def _no_forbidden_models(self) -> ModelsSettings:
        for name in type(self).model_fields:
            ref = getattr(self, name)
            if isinstance(ref, ModelRef) and ref.id in FORBIDDEN_MODEL_IDS:
                raise ValueError(f"{ref.id} has a research-only license and cannot be used")
        return self


class CorpusSettings(_Section):
    seed: int
    catalog_dir: Path
    output_dir: Path


class IngestionSettings(_Section):
    ocr_min_chars: int = Field(gt=0)
    ocr_dpi: int = Field(ge=150, le=600)
    ocr_lang: str
    page_dpi: int = Field(ge=50, le=300)
    figure_dpi: int = Field(ge=72, le=300)
    margin_pt: float = Field(ge=0)
    chunking_version: int = Field(ge=1)


class ServicesSettings(_Section):
    postgres_host: str
    postgres_port: int = Field(gt=0)
    postgres_db: str
    postgres_user: str
    minio_endpoint: str
    minio_bucket: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{2,62}$")
    minio_secure: bool
    mcp_url: str  # maintenance MCP server (streamable HTTP), MCP_URL in Docker


class RetrievalSettings(_Section):
    reranker: Literal["none", "base", "finetuned"]
    candidates_per_retriever: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    fused_top_k: int = Field(gt=0)
    keep_text: int = Field(gt=0)
    keep_figures: int = Field(ge=0)
    # Calibrated per reranker on val: a threshold only fits the model it was measured with.
    rerank_thresholds: dict[Literal["base", "finetuned"], float] = Field(default_factory=dict)
    # Agentic search (D-037): tool-choice rounds and tool calls per round.
    agent_max_steps: int = Field(ge=1, le=3)
    agent_max_tool_calls: int = Field(ge=1, le=3)

    @model_validator(mode="after")
    def _fused_list_is_large_enough(self) -> RetrievalSettings:
        if self.fused_top_k < self.keep_text + self.keep_figures:
            raise ValueError("fused_top_k must be >= keep_text + keep_figures")
        return self


class VLMSettings(_Section):
    backend: Literal["mock", "transformers", "remote"]
    use_fallback_model: bool
    remote_base_url: str | None = None
    # Model name sent to the server; Ollama names its models itself (e.g. qwen2.5vl:7b) (D-041).
    remote_model_name: str | None = None
    # Upper bounds below are the limits fixed by the project specification.
    max_images_per_call: int = Field(ge=1, le=3)
    max_image_side_px: int = Field(gt=0, le=1024)
    max_upload_bytes: int = Field(gt=0, le=5 * 1024 * 1024)
    allowed_image_formats: tuple[Literal["PNG", "JPEG"], ...] = Field(min_length=1)
    min_pixels: int = Field(gt=0)
    max_pixels: int = Field(gt=0)
    max_new_tokens: int = Field(gt=0, le=2048)
    max_context_chars: int = Field(gt=0)
    request_timeout_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_pixels_and_remote(self) -> VLMSettings:
        if self.min_pixels > self.max_pixels:
            raise ValueError("min_pixels must be <= max_pixels")
        if self.backend == "remote" and not self.remote_base_url:
            raise ValueError("the remote backend needs remote_base_url (env VLM_REMOTE_URL)")
        return self


class BudgetSettings(_Section):
    # Upper bounds are the prototype budgets of the brief (§9).
    max_mcp_calls: int = Field(ge=0, le=3)
    max_model_calls: int = Field(ge=1, le=6)
    max_processing_s: float = Field(gt=0, le=60)
    user_requests_per_hour: int = Field(gt=0)
    user_gpu_seconds_per_day: float = Field(gt=0)


class PromptSettings(_Section):
    visual_analysis: str = Field(pattern=r"^v\d+$")
    answer: str = Field(pattern=r"^v\d+$")
    evidence_check: str = Field(pattern=r"^v\d+$")
    ticket_draft: str = Field(pattern=r"^v\d+$")
    tool_selection: str = Field(pattern=r"^v\d+$")
    figure_description: str = Field(pattern=r"^v\d+$")


class SecuritySettings(_Section):
    access_token_ttl_s: int = Field(gt=0)
    approval_token_ttl_s: int = Field(gt=0, le=600)
    log_content: bool
    canary_pattern: str = Field(min_length=6)
    egress_allowlist: tuple[str, ...]


class ApiSettings(_Section):
    base_url: str  # where the Streamlit interface reaches the API
    max_pdf_bytes: int = Field(gt=0, le=20 * 1024 * 1024)
    max_pdf_pages: int = Field(gt=0, le=200)


class RetentionSettings(_Section):
    run_log_days: int = Field(gt=0)
    checkpoint_days: int = Field(gt=0)


class Settings(_Section):
    embedder: Literal["bge", "fake"]
    corpus: CorpusSettings
    models: ModelsSettings
    ingestion: IngestionSettings
    services: ServicesSettings
    retrieval: RetrievalSettings
    vlm: VLMSettings
    budgets: BudgetSettings
    prompts: PromptSettings
    security: SecuritySettings
    api: ApiSettings
    retention: RetentionSettings

    @model_validator(mode="after")
    def _finetuned_reranker_exists(self) -> Settings:
        if self.retrieval.reranker == "finetuned" and self.models.reranker_finetuned is None:
            raise ValueError("reranker=finetuned but models.reranker_finetuned is not set")
        return self


def _apply_env_overrides(raw: dict[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    """Write the allowlisted environment variables into the raw YAML tree."""
    for env_name, path in ENV_OVERRIDES.items():
        if env_name not in environ:
            continue
        node = raw
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = environ[env_name]
    return raw


def load_settings(path: Path | None = None, environ: Mapping[str, str] | None = None) -> Settings:
    """Read, override and validate the settings file."""
    env = os.environ if environ is None else environ
    settings_path = path or Path(env.get(SETTINGS_PATH_ENV, str(DEFAULT_SETTINGS_PATH)))
    raw = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{settings_path} must contain a YAML mapping")
    return Settings.model_validate(_apply_env_overrides(raw, env))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings for the running process (loaded once)."""
    return load_settings()


class MissingSecretError(RuntimeError):
    """A required secret is not set in the environment."""


def get_secret(name: str, environ: Mapping[str, str] | None = None) -> SecretStr:
    """Read a secret from the environment. The error message never contains a value."""
    if name not in SECRET_NAMES:
        raise KeyError(f"Unknown secret name: {name}")
    env = os.environ if environ is None else environ
    value = env.get(name, "")
    if not value:
        raise MissingSecretError(f"Environment variable {name} is not set (see .env.example)")
    return SecretStr(value)
