"""V3 API: equipment history, open tickets, ticket decision (approve / edit / reject), GPU cap."""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.conftest import plug_maintenance

from maintidoc.api.app import Services, create_app
from maintidoc.api.quotas import GpuQuota
from maintidoc.corpus.catalog import Catalog
from mcp_maintenance.service import MaintenanceService

Login = Callable[[TestClient, str], dict[str, str]]
QUESTION = "Le voyant TEMP orange est allumé sur EQ-PC200-01 : prépare un ticket."


@pytest.fixture()
def v3(api_services: Services, catalog: Catalog) -> tuple[TestClient, MaintenanceService]:
    service = plug_maintenance(api_services, catalog)
    return TestClient(create_app(api_services)), service


def ask(client: TestClient, headers: dict[str, str], question: str = QUESTION) -> dict[str, Any]:
    response = client.post("/v1/ask", data={"question": question}, headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def decide(client: TestClient, headers: dict[str, str], request_id: str, **decision: Any) -> Any:
    return client.post(f"/v1/tickets/{request_id}/decision", json=decision, headers=headers)


def open_ids(service: MaintenanceService, equipment_id: str) -> list[str]:
    return [t["ticket_id"] for t in service.store.open_tickets(equipment_id)]


def test_history_and_open_tickets_endpoints(
    v3: tuple[TestClient, MaintenanceService], login_as: Login
) -> None:
    client, _ = v3
    headers = login_as(client, "tech.pompes")
    history = client.get("/v1/equipment/EQ-PC200-01/history", headers=headers).json()
    assert history["model"] == "PC-200" and len(history["interventions"]) == 4
    tickets = client.get("/v1/equipment/EQ-PC200-01/tickets", headers=headers).json()
    assert [t["ticket_id"] for t in tickets["tickets"]] == ["TK-2026-0001"]


@pytest.mark.parametrize("equipment_id", ["EQ-CV55-01", "EQ-PC999-01", "PC-200", "eq-pc200-01"])
def test_history_of_forbidden_unknown_or_malformed_equipment_is_404(
    v3: tuple[TestClient, MaintenanceService], login_as: Login, equipment_id: str
) -> None:
    client, _ = v3
    headers = login_as(client, "tech.pompes")
    response = client.get(f"/v1/equipment/{equipment_id}/history", headers=headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Équipement introuvable ou non autorisé."


def test_history_needs_a_session(v3: tuple[TestClient, MaintenanceService]) -> None:
    client, _ = v3
    assert client.get("/v1/equipment/EQ-PC200-01/history").status_code == 401


def test_ask_approve_creates_the_ticket_once(
    v3: tuple[TestClient, MaintenanceService], login_as: Login
) -> None:
    client, service = v3
    headers = login_as(client, "tech.pompes")
    body = ask(client, headers)
    assert body["pending_approval"] and body["ticket_draft"]["equipment_id"] == "EQ-PC200-01"
    request_id, content_hash = body["request_id"], body["ticket_content_hash"]
    pending = client.get(f"/v1/tickets/{request_id}", headers=headers).json()
    assert pending["status"] == "pending" and pending["ticket_content_hash"] == content_hash
    result = decide(client, headers, request_id, action="approve", content_hash=content_hash)
    assert result.status_code == 200, result.text
    created = result.json()
    assert created["status"] == "created" and created["ticket_id"] == "TK-2026-0003"
    assert "TK-2026-0003" in open_ids(service, "EQ-PC200-01")
    again = decide(client, headers, request_id, action="approve", content_hash=content_hash)
    assert again.status_code == 404  # the request is closed: nothing to approve
    assert open_ids(service, "EQ-PC200-01").count("TK-2026-0003") == 1


def test_edit_then_approve_creates_the_edited_content(
    v3: tuple[TestClient, MaintenanceService], login_as: Login
) -> None:
    client, service = v3
    headers = login_as(client, "tech.pompes")
    body = ask(client, headers)
    request_id = body["request_id"]
    edited = decide(
        client,
        headers,
        request_id,
        action="edit",
        title="EQ-PC200-01 : surchauffe, contrôle du refroidissement",
        description="Voyant TEMP orange. Contrôler le circuit de refroidissement.",
    ).json()
    assert edited["status"] == "pending"
    assert edited["ticket_content_hash"] != body["ticket_content_hash"]
    stale = decide(
        client, headers, request_id, action="approve", content_hash=body["ticket_content_hash"]
    )
    assert stale.status_code == 409  # the old content is no longer the pending one
    created = decide(
        client, headers, request_id, action="approve", content_hash=edited["ticket_content_hash"]
    ).json()
    assert created["status"] == "created"
    row = service.store._db.execute(
        "SELECT title FROM tickets WHERE ticket_id = ?", (created["ticket_id"],)
    ).fetchone()
    assert row["title"] == "EQ-PC200-01 : surchauffe, contrôle du refroidissement"


def test_reject_creates_nothing(v3: tuple[TestClient, MaintenanceService], login_as: Login) -> None:
    client, service = v3
    headers = login_as(client, "tech.pompes")
    request_id = ask(client, headers)["request_id"]
    result = decide(client, headers, request_id, action="reject").json()
    assert result["status"] == "rejected"
    assert open_ids(service, "EQ-PC200-01") == ["TK-2026-0001"]


def test_another_user_cannot_see_or_decide_the_draft(
    v3: tuple[TestClient, MaintenanceService], login_as: Login
) -> None:
    client, service = v3
    owner = login_as(client, "tech.pompes")
    body = ask(client, owner)
    other = login_as(client, "resp.maintenance")
    request_id, content_hash = body["request_id"], body["ticket_content_hash"]
    assert client.get(f"/v1/tickets/{request_id}", headers=other).status_code == 404
    response = decide(client, other, request_id, action="approve", content_hash=content_hash)
    assert response.status_code == 404
    assert open_ids(service, "EQ-PC200-01") == ["TK-2026-0001"]


@pytest.mark.parametrize(
    "decision",
    [
        {"action": "approve"},  # no content hash
        {"action": "approve", "content_hash": "abc"},
        {"action": "edit", "title": "Titre seul"},
        {"action": "supprimer"},
    ],
)
def test_malformed_decisions_are_rejected(
    v3: tuple[TestClient, MaintenanceService], login_as: Login, decision: dict[str, Any]
) -> None:
    client, _ = v3
    headers = login_as(client, "tech.pompes")
    request_id = ask(client, headers)["request_id"]
    assert decide(client, headers, request_id, **decision).status_code == 422


def test_an_invalid_edit_is_refused(
    v3: tuple[TestClient, MaintenanceService], login_as: Login
) -> None:
    client, _ = v3
    headers = login_as(client, "tech.pompes")
    request_id = ask(client, headers)["request_id"]
    response = decide(
        client, headers, request_id, action="edit", title="ligne 1\nligne 2", description="x"
    )
    assert response.status_code == 400


def test_an_expired_draft_cannot_be_approved(
    v3: tuple[TestClient, MaintenanceService], login_as: Login, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, service = v3
    headers = login_as(client, "tech.pompes")
    body = ask(client, headers)
    monkeypatch.setattr("maintidoc.api.app.expired", lambda ticket, window: True)
    response = decide(
        client,
        headers,
        body["request_id"],
        action="approve",
        content_hash=body["ticket_content_hash"],
    )
    assert response.status_code == 410
    assert open_ids(service, "EQ-PC200-01") == ["TK-2026-0001"]


def test_unknown_request_ids_are_404(
    v3: tuple[TestClient, MaintenanceService], login_as: Login
) -> None:
    client, _ = v3
    headers = login_as(client, "tech.pompes")
    for request_id in ("0" * 32, "../../etc", "x" * 40):
        assert client.get(f"/v1/tickets/{request_id}", headers=headers).status_code == 404
        assert decide(client, headers, request_id, action="reject").status_code == 404


def test_without_maintenance_service_the_endpoints_say_so(
    api_services: Services, login_as: Login
) -> None:
    client = TestClient(create_app(api_services))
    headers = login_as(client, "tech.pompes")
    assert client.get("/v1/equipment/EQ-PC200-01/history", headers=headers).status_code == 503
    body = ask(client, headers)
    assert not body["pending_approval"] and body["notices"]


def test_the_daily_gpu_cap_returns_429(api_services: Services, login_as: Login) -> None:
    api_services.gpu_quota = GpuQuota(per_day=10.0)
    client = TestClient(create_app(api_services))
    headers = login_as(client, "tech.pompes")
    assert ask(client, headers)["output"]
    api_services.gpu_quota.add("tech.pompes", 10.0)
    response = client.post("/v1/ask", data={"question": QUESTION}, headers=headers)
    assert response.status_code == 429 and "GPU" in response.json()["detail"]
    other = login_as(client, "tech.compresseurs")
    assert client.post("/v1/ask", data={"question": QUESTION}, headers=other).status_code == 200
