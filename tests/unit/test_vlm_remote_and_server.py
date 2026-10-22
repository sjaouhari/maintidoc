"""P5: the remote client (mocked HTTP transport) and the Kaggle server (in-process ASGI)."""

import base64
import io
import json
from typing import Any

import httpx2
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from maintidoc.config import load_settings
from maintidoc.security.egress import guarded_client
from maintidoc.vlm.base import VLMRequest
from maintidoc.vlm.remote import RemoteBackend, RemoteVLMError
from vlm_server.server import EchoGenerator, create_app

LIMITS = load_settings(environ={}).vlm
KEY = "k" * 32


def backend(handler: Any) -> RemoteBackend:
    client = guarded_client(frozenset({"vlm.test"}), transport=httpx2.MockTransport(handler))
    return RemoteBackend(
        "https://vlm.test/v1", KEY, "Qwen/Qwen2.5-VL-7B-Instruct", "rev", LIMITS, client
    )


def test_remote_request_format_and_response_parsing() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"], seen["auth"] = str(request.url), request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            json={
                "model": "Qwen/Qwen2.5-VL-7B-Instruct",
                "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 40},
                "maintidoc": {"model_revision": "cc59", "gpu_seconds": 4.2},
            },
        )

    request = VLMRequest(
        "answer", "Système", "Question", images=[Image.new("RGB", (40, 30))], max_new_tokens=300
    )
    response = backend(handler).generate(request)
    assert seen["url"] == "https://vlm.test/v1/chat/completions" and seen["auth"] == f"Bearer {KEY}"
    messages = seen["body"]["messages"]
    assert messages[0] == {"role": "system", "content": "Système"}
    assert messages[1]["content"][0] == {"type": "text", "text": "Question"}
    assert messages[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert seen["body"]["max_tokens"] == 300 and seen["body"]["temperature"] == 0.0
    assert (response.text, response.model_revision, response.gpu_seconds) == (
        '{"ok": true}',
        "cc59",
        4.2,
    )
    assert (response.input_tokens, response.output_tokens) == (900, 40)


def test_remote_errors_are_reported() -> None:
    with pytest.raises(RemoteVLMError, match="HTTP 503"):
        backend(lambda r: httpx2.Response(503)).generate(VLMRequest("answer", "s", "u"))
    with pytest.raises(RemoteVLMError, match="unexpected"):
        backend(lambda r: httpx2.Response(200, json={"choices": []})).generate(
            VLMRequest("answer", "s", "u")
        )


# --- server -----------------------------------------------------------------------------------


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(EchoGenerator(), KEY))


def data_url(size: tuple[int, int] = (60, 40), fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 200, 10)).save(buffer, format=fmt)
    mime = "png" if fmt == "PNG" else "jpeg"
    return f"data:image/{mime};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def chat_body(images: list[str]) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": "Que montre la photo ?"}]
    content += [{"type": "image_url", "image_url": {"url": url}} for url in images]
    return {
        "messages": [
            {"role": "system", "content": "Tu es un assistant."},
            {"role": "user", "content": content},
        ],
        "max_tokens": 64,
    }


def test_server_requires_the_api_key(client: TestClient) -> None:
    assert client.post("/v1/chat/completions", json=chat_body([])).status_code == 401
    wrong = {"Authorization": "Bearer " + "x" * 32}
    assert client.post("/v1/chat/completions", json=chat_body([]), headers=wrong).status_code == 401
    assert client.get("/health").json() == {"status": "ok", "model": "echo"}


def test_server_answers_in_the_openai_format(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json=chat_body([data_url((2000, 1000), "JPEG")]),
        headers={"Authorization": f"Bearer {KEY}"},
    )
    assert response.status_code == 200
    body = response.json()
    echo = json.loads(body["choices"][0]["message"]["content"])
    assert echo["images"] == [[1024, 512]]  # resized to the 1024 px limit
    assert body["maintidoc"]["model_revision"] == "echo-1" and body["maintidoc"]["gpu_seconds"] >= 0


@pytest.mark.parametrize(
    ("images", "status"),
    [
        ([data_url()] * 4, 400),  # too many images
        (["data:image/gif;base64,R0lGODlh"], 400),  # not PNG / JPEG
        (["data:image/png;base64,not-base64!"], 400),
        (["data:image/png;base64," + base64.b64encode(b"%PDF" * 10).decode()], 400),  # wrong bytes
    ],
)
def test_server_enforces_its_limits(client: TestClient, images: list[str], status: int) -> None:
    response = client.post(
        "/v1/chat/completions", json=chat_body(images), headers={"Authorization": f"Bearer {KEY}"}
    )
    assert response.status_code == status


def test_server_refuses_a_short_api_key() -> None:
    with pytest.raises(ValueError):
        create_app(EchoGenerator(), "short")
