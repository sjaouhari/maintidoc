"""Remote VLM through an OpenAI-compatible `/v1/chat/completions` endpoint (the Kaggle server).

Images are sent as base64 PNG data URLs. The URL and the API key come from the environment
(VLM_REMOTE_URL, VLM_API_KEY); the HTTP client only reaches allowlisted hosts.
"""

from __future__ import annotations

import base64
import time
from typing import Any

import httpx2

from maintidoc.config import VLMSettings
from maintidoc.vlm.base import VLMRequest, VLMResponse, check_request
from maintidoc.vlm.images import to_png


class RemoteVLMError(RuntimeError):
    """The remote server failed or answered something unusable."""


class RemoteBackend:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        model_revision: str,
        limits: VLMSettings,
        client: httpx2.Client,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model_id, self.model_revision, self.limits = model_id, model_revision, limits
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client

    def _payload(self, request: VLMRequest) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": request.user}]
        for image in request.images:
            data = base64.b64encode(to_png(image)).decode("ascii")
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
            )
        return {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": content},
            ],
            "max_tokens": request.max_new_tokens,
            "temperature": 0.0,
        }

    def generate(self, request: VLMRequest) -> VLMResponse:
        check_request(request, self.limits)
        start = time.perf_counter()
        try:
            response = self._client.post(
                self.url,
                json=self._payload(request),
                headers=self._headers,
                timeout=self.limits.request_timeout_s,
            )
        except httpx2.HTTPError as error:
            raise RemoteVLMError(f"VLM server unreachable: {type(error).__name__}") from error
        if response.status_code != 200:
            raise RemoteVLMError(f"VLM server answered HTTP {response.status_code}")
        body = response.json()
        try:
            text = str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as error:
            raise RemoteVLMError("unexpected answer from the VLM server") from error
        usage = body.get("usage") or {}
        extra = body.get("maintidoc") or {}
        return VLMResponse(
            text=text,
            model_id=str(body.get("model", self.model_id)),
            model_revision=str(extra.get("model_revision", self.model_revision)),
            latency_ms=int((time.perf_counter() - start) * 1000),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            gpu_seconds=extra.get("gpu_seconds"),
        )
