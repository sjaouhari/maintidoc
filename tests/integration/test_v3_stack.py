"""V3 on the running stack: encrypted Postgres checkpoints, the MCP container, and the demo
scenario history -> draft -> approve through the API (`make app`)."""

import datetime as dt
import os
import socket
import uuid
from typing import Any

import httpx2
import psycopg
import pytest

from maintidoc.agent.budgets import RequestBudget
from maintidoc.agent.checkpoints import postgres_checkpointer, purge_old_threads
from maintidoc.agent.mcp_client import McpMaintenance
from maintidoc.agent.tickets import TicketWorkflow
from maintidoc.auth.tokens import create_access_token
from maintidoc.config import Settings, get_secret
from maintidoc.schemas import TicketDraft
from maintidoc.storage.metadata import postgres_conninfo

pytestmark = pytest.mark.integration
API = "http://127.0.0.1:8000"
MCP = "http://127.0.0.1:8100/mcp"
DRAFT = TicketDraft(
    equipment_id="EQ-CV110-01",
    title="EQ-CV110-01 : contrôle intégration chiffrée",
    description="Texte témoin du test d'intégration des checkpoints chiffrés.",
)


def reachable(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return True
    except OSError:
        return False


class RecordingTools:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def create_ticket(self, equipment_id: str, title: str, description: str, token: str) -> Any:
        self.calls.append(title)
        return {"ticket_id": "TK-TEST-0001", "duplicate": False}


def test_postgres_checkpoints_are_encrypted_and_purged(stack_settings: Settings) -> None:
    conninfo = postgres_conninfo(stack_settings)
    saver = postgres_checkpointer(conninfo, get_secret("CHECKPOINT_SECRET").get_secret_value())
    calls: list[str] = []
    flow = TicketWorkflow(
        saver, stack_settings.budgets, lambda token, budget: RecordingTools(calls)
    )
    request_id = uuid.uuid4().hex
    flow.start(request_id, "tech.compresseurs", DRAFT, RequestBudget(3, 6, 60))
    try:
        with psycopg.connect(conninfo) as conn:
            rows = [
                bytes(str(row), "utf-8")
                for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
                for row in conn.execute(
                    f"SELECT * FROM {table} WHERE thread_id = %s",  # noqa: S608 (fixed names)
                    (request_id,),
                )
            ]
        assert rows  # the pending approval is stored ...
        stored = b"".join(rows)
        for clear in ("tech.compresseurs", "intégration chiffrée", "Texte témoin", "EQ-CV110-01"):
            assert clear.encode() not in stored  # ... but nothing personal is readable
        assert flow.pending(request_id, "tech.compresseurs") is not None
        approved = flow.resume(
            request_id,
            "unused",
            {"action": "approve", "content_hash": DRAFT.content_hash(), "approval_token": "t"},
        )
        assert approved.status == "created" and calls == [DRAFT.title]
    finally:
        later = dt.datetime.now(dt.UTC) + dt.timedelta(
            days=stack_settings.retention.checkpoint_days + 1
        )
        assert request_id in purge_old_threads(
            saver, stack_settings.retention.checkpoint_days, later
        )
    assert flow.pending(request_id, "tech.compresseurs") is None


@pytest.fixture(scope="module")
def mcp(stack_settings: Settings) -> str:
    if not reachable(8100):
        pytest.skip("the MCP server is not running: `make app` first")
    return MCP


def test_the_mcp_container_authorizes_with_the_users_token(mcp: str) -> None:
    secret = get_secret("JWT_SECRET").get_secret_value()
    budget = RequestBudget(3, 6, 60)
    pumps = McpMaintenance(
        mcp, create_access_token("tech.pompes", secret, 600), frozenset({"127.0.0.1"}), budget
    )
    history = pumps.history("EQ-PC200-01")
    assert history["model"] == "PC-200" and len(history["interventions"]) >= 4
    with pytest.raises(Exception, match="introuvable ou non autorisé"):
        pumps.history("EQ-CV55-01")


@pytest.fixture(scope="module")
def api(stack_settings: Settings) -> httpx2.Client:
    if not reachable(8000):
        pytest.skip("the API is not running: `make app` first")
    return httpx2.Client(base_url=API, timeout=120)


def login(api: httpx2.Client, username: str) -> dict[str, str]:
    response = api.post(
        "/v1/auth/login", data={"username": username, "password": os.environ["DEMO_PASSWORD"]}
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_demo_scenario_history_draft_approve(api: httpx2.Client) -> None:
    """L3.6: the question reads the history through MCP, a draft waits, the approval creates it
    once, a replay creates nothing."""
    headers = login(api, "tech.compresseurs")
    response = api.post(
        "/v1/ask",
        data={"question": "Alarme sur le compresseur EQ-CV75-02 : prépare un ticket."},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["equipment_id"] == "EQ-CV75-02" and body["history"]
    assert body["pending_approval"] and body["meta"]["mcp_calls"] == 2
    path = f"/v1/tickets/{body['request_id']}/decision"
    decision = {"action": "approve", "content_hash": body["ticket_content_hash"]}
    created = api.post(path, json=decision, headers=headers).json()
    assert created["status"] == "created", created
    assert api.post(path, json=decision, headers=headers).status_code == 404
    tickets = api.get("/v1/equipment/EQ-CV75-02/tickets", headers=headers).json()["tickets"]
    assert [t["ticket_id"] for t in tickets].count(created["ticket_id"]) == 1
