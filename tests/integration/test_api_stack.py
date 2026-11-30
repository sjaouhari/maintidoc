"""The running API (`make app`) on the real index: answers, citations and access control."""

import os
import socket

import httpx2
import pytest

from maintidoc.config import Settings

pytestmark = pytest.mark.integration
API = "http://127.0.0.1:8000"
SCHEMA = "/v1/elements/schema_elec_cv55/1.0/page_1"


@pytest.fixture(scope="module")
def client(stack_settings: Settings) -> httpx2.Client:
    try:
        socket.create_connection(("127.0.0.1", 8000), timeout=1).close()
    except OSError:
        pytest.skip("the API is not running: `make app` first")
    return httpx2.Client(base_url=API, timeout=120)


def token(client: httpx2.Client, username: str) -> dict[str, str]:
    response = client.post(
        "/v1/auth/login", data={"username": username, "password": os.environ["DEMO_PASSWORD"]}
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_health(client: httpx2.Client) -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_pump_question_cites_accessible_pump_documents(client: httpx2.Client) -> None:
    pumps = token(client, "tech.pompes")
    response = client.post(
        "/v1/ask",
        data={"question": "Le voyant TEMP orange est allumé sur la pompe PC-200, que faire ?"},
        headers=pumps,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["output"]["status"] in {"answered", "insufficient_evidence"}
    for ref in body["output"]["citations"]:
        path = f"/v1/elements/{ref['document_id']}/{ref['document_version']}/{ref['element_id']}"
        assert client.get(path, headers=pumps).status_code == 200


def test_restricted_schematic_needs_the_electrical_clearance(client: httpx2.Client) -> None:
    assert client.get(SCHEMA, headers=token(client, "tech.pompes")).status_code == 404
    assert client.get(SCHEMA, headers=token(client, "resp.maintenance")).status_code == 200
