"""V1 API: login, question (+ photo), cited element display, PDF upload (in-memory stores)."""

import io
import json
import logging
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from maintidoc.api.app import Services, create_app
from maintidoc.api.quotas import RequestQuota

Login = Callable[[TestClient, str], dict[str, str]]
QUESTION = "Le voyant TEMP orange est allumé sur la pompe PC-200, que faire ?"


def png_bytes(size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "gray").save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_the_index_version(api_services: Services) -> None:
    client = TestClient(create_app(api_services))
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["index_version"] != "vide"


def test_login_and_me(api_services: Services, login_as: Login) -> None:
    client = TestClient(create_app(api_services))
    headers = login_as(client, "tech.pompes")
    assert client.get("/v1/me", headers=headers).json()["groups"] == ["maint_pompes"]


def test_wrong_password_is_refused(api_services: Services) -> None:
    client = TestClient(create_app(api_services))
    response = client.post(
        "/v1/auth/login", data={"username": "tech.pompes", "password": "mauvais"}
    )
    assert response.status_code == 401


def test_ask_returns_a_cited_answer(api_services: Services, login_as: Login) -> None:
    client = TestClient(create_app(api_services))
    response = client.post(
        "/v1/ask", data={"question": QUESTION}, headers=login_as(client, "tech.pompes")
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["output"]["status"] == "answered"
    assert body["output"]["citations"] and body["meta"]["model_calls"] == 3
    assert body["request_id"] == body["meta"]["request_id"]


def test_ask_with_a_photo(api_services: Services, login_as: Login) -> None:
    client = TestClient(create_app(api_services))
    response = client.post(
        "/v1/ask",
        data={"question": "Que signifie ce voyant ?"},
        files={"photo": ("panneau.png", png_bytes(), "image/png")},
        headers=login_as(client, "tech.pompes"),
    )
    assert response.status_code == 200, response.text
    assert response.json()["output"]["status"] == "needs_clarification"


def test_cited_element_text_and_page_image(api_services: Services, login_as: Login) -> None:
    client = TestClient(create_app(api_services))
    headers = login_as(client, "tech.pompes")
    body = client.post("/v1/ask", data={"question": QUESTION}, headers=headers).json()
    ref = body["output"]["citations"][0]
    path = f"/v1/elements/{ref['document_id']}/{ref['document_version']}/{ref['element_id']}"
    element = client.get(path, headers=headers).json()
    assert element["page"] == ref["page"] and element["text"]
    image = client.get(path + "/image", headers=headers)
    assert image.status_code == 200 and image.content.startswith(b"\x89PNG")


def test_quota_gives_429(api_services: Services, login_as: Login) -> None:
    api_services.quota = RequestQuota(per_hour=1)
    client = TestClient(create_app(api_services))
    headers = login_as(client, "tech.pompes")
    assert client.post("/v1/ask", data={"question": QUESTION}, headers=headers).status_code == 200
    assert client.post("/v1/ask", data={"question": QUESTION}, headers=headers).status_code == 429


def test_logs_hold_metadata_only(
    api_services: Services, login_as: Login, caplog: pytest.LogCaptureFixture
) -> None:
    """Hard rule 8: no question, answer or clear user id in the logs by default."""
    client = TestClient(create_app(api_services))
    with caplog.at_level(logging.INFO, logger="maintidoc.requests"):
        client.post("/v1/ask", data={"question": QUESTION}, headers=login_as(client, "tech.pompes"))
    records = [json.loads(r.getMessage()) for r in caplog.records]
    assert records and records[-1]["answer_status"] == "answered"
    text = caplog.text
    assert "TEMP orange" not in text and "tech.pompes" not in text and "content" not in text


def test_upload_indexes_a_pdf_for_the_chosen_groups(
    upload_services: Services, corpus_pdf: bytes, login_as: Login
) -> None:
    client = TestClient(create_app(upload_services))
    response = client.post(
        "/v1/documents",
        data={
            "title": "Manuel chargé PC-200",
            "family": "pompes",
            "models": "PC-200",
            "access_groups": ["maint_pompes"],
        },
        files={"file": ("manuel.pdf", corpus_pdf, "application/pdf")},
        headers=login_as(client, "resp.maintenance"),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["document_id"] == "televerse_manuel_charge_pc_200" and body["elements"] > 0
    pumps = login_as(client, "tech.pompes")
    page = f"/v1/elements/{body['document_id']}/1.0/page_1"
    assert client.get(page, headers=pumps).status_code == 200
    assert client.get(page, headers=login_as(client, "tech.compresseurs")).status_code == 404
    again = client.post(
        "/v1/documents",
        data={
            "title": "Manuel chargé PC-200",
            "family": "pompes",
            "access_groups": ["maint_pompes"],
        },
        files={"file": ("manuel.pdf", corpus_pdf, "application/pdf")},
        headers=login_as(client, "resp.maintenance"),
    )
    assert again.status_code == 409


@pytest.fixture()
def corpus_pdf(corpus: Path) -> bytes:
    return (corpus / "pdfs" / "manuel_pc200_v3.0.pdf").read_bytes()
