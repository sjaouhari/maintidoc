"""API access rules: authentication, second ACL check at display (hard rule 2), upload limits
(hard rule 6), roles."""

import io
import time
from collections.abc import Callable
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from maintidoc.api.app import Services, create_app
from maintidoc.auth.tokens import create_access_token
from maintidoc.schemas import AgentResponse, AnswerOutput, RunMeta, User

Login = Callable[[TestClient, str], dict[str, str]]
SCHEMA_PAGE = "/v1/elements/schema_elec_cv55/1.0/page_1"


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/v1/me"), ("post", "/v1/ask"), ("get", SCHEMA_PAGE), ("post", "/v1/documents")],
)
def test_every_route_needs_a_token(api_services: Services, method: str, path: str) -> None:
    client = TestClient(create_app(api_services))
    assert getattr(client, method)(path).status_code == 401


def test_forged_expired_and_unsigned_tokens_are_refused(api_services: Services) -> None:
    client = TestClient(create_app(api_services))
    secret = api_services.jwt_secret
    forged = create_access_token("resp.maintenance", "an-other-secret-0123456789abcdef-xyz", 60)
    expired = create_access_token("tech.pompes", secret, 60, now=time.time() - 3600)
    unsigned = jwt.encode({"sub": "resp.maintenance", "iat": 1, "exp": 9999999999}, None, "none")
    unknown = create_access_token("intrus", secret, 60)
    for token in (forged, expired, unsigned, unknown):
        assert client.get("/v1/me", headers=bearer(token)).status_code == 401


def test_elements_of_another_group_are_not_shown(api_services: Services, login_as: Login) -> None:
    client = TestClient(create_app(api_services))
    assert client.get(SCHEMA_PAGE, headers=login_as(client, "tech.pompes")).status_code == 404
    image = client.get(SCHEMA_PAGE + "/image", headers=login_as(client, "tech.pompes"))
    assert image.status_code == 404
    allowed = client.get(SCHEMA_PAGE, headers=login_as(client, "resp.maintenance"))
    assert allowed.status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/v1/elements/schema_elec_cv55/1.0/..%2F..%2Fsecret",
        "/v1/elements/Schema-Elec/1.0/page_1",
        "/v1/elements/schema_elec_cv55/v1/page_1",
    ],
)
def test_malformed_element_paths_are_refused(
    api_services: Services, login_as: Login, path: str
) -> None:
    client = TestClient(create_app(api_services))
    assert client.get(path, headers=login_as(client, "resp.maintenance")).status_code == 404


class LeakyAssistant:
    """Simulates a bug: an answer citing an element the user may not see."""

    def ask(
        self, question: str, user: User, photo: Any, request_id: str, access_token: str = ""
    ) -> Any:
        ref = {"document_id": "schema_elec_cv55", "document_version": "1.0", "page": 1}
        ref["element_id"] = "page_1"
        output = AnswerOutput.model_validate(
            {
                "status": "answered",
                "answer": "Voir le schéma.",
                "claims": [{"text": "Voir le schéma.", "kind": "source", "citations": [ref]}],
                "citations": [ref],
            }
        )
        meta = RunMeta(
            request_id=request_id,
            model_id="m",
            model_revision="r",
            prompt_versions={},
            reranker_version="none",
            index_version="x",
            model_calls=0,
            mcp_calls=0,
            processing_ms=0,
        )
        return AgentResponse(request_id=request_id, output=output, meta=meta), 0.0


def test_a_citation_to_an_inaccessible_element_blocks_the_response(
    api_services: Services, login_as: Login
) -> None:
    api_services.assistant = LeakyAssistant()  # type: ignore[assignment]
    client = TestClient(create_app(api_services))
    response = client.post(
        "/v1/ask", data={"question": "schéma"}, headers=login_as(client, "tech.pompes")
    )
    assert response.status_code == 500
    assert "schema_elec_cv55" not in response.text


def png_bytes(size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("content", "status"),
    [
        (b"%PDF-1.7 pas une image", 400),  # the real format is sniffed from the bytes
        (b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024), 413),  # over 5 MB
    ],
    ids=["not-an-image", "too-large"],
)
def test_photo_upload_limits(
    api_services: Services, login_as: Login, content: bytes, status: int
) -> None:
    client = TestClient(create_app(api_services))
    response = client.post(
        "/v1/ask",
        data={"question": "Que signifie ce voyant ?"},
        files={"photo": ("photo.png", content, "image/png")},
        headers=login_as(client, "tech.pompes"),
    )
    assert response.status_code == status


def upload(client: TestClient, headers: dict[str, str], content: bytes, groups: list[str]) -> Any:
    return client.post(
        "/v1/documents",
        data={"title": "Document essai", "family": "pompes", "access_groups": groups},
        files={"file": ("doc.pdf", content, "application/pdf")},
        headers=headers,
    )


def test_only_a_manager_uploads(api_services: Services, login_as: Login) -> None:
    client = TestClient(create_app(api_services))
    response = upload(client, login_as(client, "tech.pompes"), b"%PDF-1.7", ["maint_pompes"])
    assert response.status_code == 403


def test_a_manager_cannot_grant_a_group_they_lack(api_services: Services, login_as: Login) -> None:
    api_services.users["resp.pompes"] = User(
        user_id="resp.pompes", display_name="Resp", role="responsable", groups=["maint_pompes"]
    )
    client = TestClient(create_app(api_services))
    headers = login_as(client, "resp.pompes")
    response = upload(client, headers, b"%PDF-1.7", ["habilitation_electrique"])
    assert response.status_code == 400


def test_upload_checks_the_real_format(api_services: Services, login_as: Login) -> None:
    client = TestClient(create_app(api_services))
    headers = login_as(client, "resp.maintenance")
    assert upload(client, headers, png_bytes((10, 10)), ["maint_pompes"]).status_code == 415
    assert upload(client, headers, b"%PDF-1.7 truncated", ["maint_pompes"]).status_code == 400
