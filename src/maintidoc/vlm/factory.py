"""Choose the VLM backend from the settings: mock | transformers | remote."""

from __future__ import annotations

from collections.abc import Iterable

from maintidoc.config import Settings, get_secret
from maintidoc.security.egress import allowed_hosts, guarded_client
from maintidoc.vlm.base import VLMBackend
from maintidoc.vlm.mock import MockBackend
from maintidoc.vlm.remote import RemoteBackend


def make_backend(settings: Settings, extra_allowed_urls: Iterable[str] = ()) -> VLMBackend:
    vlm = settings.vlm
    ref = settings.models.vlm_fallback if vlm.use_fallback_model else settings.models.vlm
    if vlm.backend == "mock":
        return MockBackend(limits=vlm)
    if vlm.backend == "transformers":
        from maintidoc.vlm.transformers_backend import TransformersBackend

        return TransformersBackend(ref, vlm)
    if vlm.remote_base_url is None:  # excluded by the settings validator, kept for the type checker
        raise ValueError("the remote backend needs VLM_REMOTE_URL")
    client = guarded_client(allowed_hosts(settings, extra_allowed_urls))
    api_key = get_secret("VLM_API_KEY").get_secret_value()
    return RemoteBackend(vlm.remote_base_url, api_key, ref.id, ref.revision, vlm, client)
