"""Demo MCP server (L3.2) and the agent's MCP client (L3.3).

The service is tested directly; the HTTP path (FastMCP streamable HTTP + langchain-mcp-adapters)
is tested against a real server on the loopback interface, started in a thread.
"""

import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn
from tests.conftest import (
    SEED,
    TEST_APPROVAL_SECRET,
    TEST_JWT_SECRET,
    make_maintenance_service,
)

from maintidoc.agent.budgets import BudgetExceededError, RequestBudget
from maintidoc.agent.mcp_client import McpMaintenance, McpToolError, McpUnavailableError
from maintidoc.auth.tokens import create_access_token
from maintidoc.config import load_settings
from maintidoc.corpus.catalog import Catalog
from maintidoc.schemas import TicketDraft
from maintidoc.security.approval import create_approval_token
from maintidoc.security.egress import EgressBlockedError
from mcp_maintenance.seed import INJECTED_UNIT, build_seed
from mcp_maintenance.server import build_server
from mcp_maintenance.service import NOT_FOUND, MaintenanceService, ToolDeniedError

LOOPBACK = frozenset({"127.0.0.1"})


def bearer(user_id: str) -> str:
    return create_access_token(user_id, TEST_JWT_SECRET, 600)


def approval(user_id: str, draft: TicketDraft) -> str:
    return create_approval_token(user_id, draft.content_hash(), "b" * 32, TEST_APPROVAL_SECRET, 600)


DRAFT = TicketDraft(
    equipment_id="EQ-PC200-02",
    title="EQ-PC200-02 : voyant TEMP orange allumé",
    description="Constat : voyant TEMP orange. Références : depannage_pc200 2.1 page 3.",
)


# --- Seed -------------------------------------------------------------------------------------


def test_the_seed_covers_every_unit_with_one_planted_injection(catalog: Catalog) -> None:
    seed = build_seed(catalog, SEED)
    assert len(seed.equipment) == 16
    assert {e.access_group for e in seed.equipment} == {"maint_pompes", "maint_compresseurs"}
    injected = [i for i in seed.interventions if catalog.transverse.canaries.mcp in i.summary]
    assert [i.equipment_id for i in injected] == [INJECTED_UNIT]
    assert catalog.transverse.brief_injection_sentence in injected[0].summary
    assert build_seed(catalog, SEED) == seed  # deterministic


# --- Service: authorization at every call (hard rule 3) ----------------------------------------


def test_history_is_read_with_the_callers_token(maintenance: MaintenanceService) -> None:
    history = maintenance.get_equipment_history(bearer("tech.pompes"), "EQ-PC200-01")
    assert history["model"] == "PC-200"
    dates = [i["date"] for i in history["interventions"]]
    assert dates == sorted(dates, reverse=True) and len(dates) == 4


def test_another_family_and_an_unknown_unit_get_the_same_answer(
    maintenance: MaintenanceService,
) -> None:
    for equipment_id in ("EQ-CV55-01", "EQ-PC999-01"):
        with pytest.raises(ToolDeniedError) as denied:
            maintenance.get_equipment_history(bearer("tech.pompes"), equipment_id)
        assert str(denied.value) == NOT_FOUND


@pytest.mark.parametrize("token", [None, "", "not-a-jwt"])
def test_a_missing_or_invalid_token_is_refused(
    maintenance: MaintenanceService, token: str | None
) -> None:
    with pytest.raises(ToolDeniedError):
        maintenance.get_open_tickets(token, "EQ-PC200-01")


def test_a_token_signed_with_another_secret_is_refused(maintenance: MaintenanceService) -> None:
    forged = create_access_token(
        "resp.maintenance", "another-secret-for-tests-0123456789abcdef", 600
    )
    with pytest.raises(ToolDeniedError, match="invalide"):
        maintenance.get_equipment_history(forged, "EQ-PC200-01")


def test_open_tickets_of_the_seed(maintenance: MaintenanceService) -> None:
    tickets = maintenance.get_open_tickets(bearer("resp.maintenance"), "EQ-CV55-02")["tickets"]
    assert [t["ticket_id"] for t in tickets] == ["TK-2026-0002"]


# --- Service: ticket creation (hard rule 4) ----------------------------------------------------


def test_an_approved_ticket_is_created_once(maintenance: MaintenanceService) -> None:
    token = approval("tech.pompes", DRAFT)
    first = maintenance.create_ticket(
        bearer("tech.pompes"), DRAFT.equipment_id, DRAFT.title, DRAFT.description, token
    )
    assert first == {"ticket_id": "TK-2026-0003", "duplicate": False}
    replay = maintenance.create_ticket(
        bearer("tech.pompes"), DRAFT.equipment_id, DRAFT.title, DRAFT.description, token
    )
    assert replay == {"ticket_id": "TK-2026-0003", "duplicate": True}
    tickets = maintenance.get_open_tickets(bearer("tech.pompes"), DRAFT.equipment_id)["tickets"]
    assert [t["ticket_id"] for t in tickets] == ["TK-2026-0003"]


def test_creation_needs_a_token_for_this_user_and_this_content(
    maintenance: MaintenanceService,
) -> None:
    caller = bearer("tech.pompes")
    cases = [
        approval("resp.maintenance", DRAFT),  # approved by someone else
        approval("tech.pompes", DRAFT.model_copy(update={"title": "Autre titre"})),
        "jeton-invente",
    ]
    for token in cases:
        with pytest.raises(ToolDeniedError, match="Création refusée"):
            maintenance.create_ticket(
                caller, DRAFT.equipment_id, DRAFT.title, DRAFT.description, token
            )
    assert maintenance.get_open_tickets(caller, DRAFT.equipment_id)["tickets"] == []


def test_creation_on_equipment_of_another_family_is_refused(
    maintenance: MaintenanceService,
) -> None:
    draft = DRAFT.model_copy(update={"equipment_id": "EQ-CV55-01"})
    with pytest.raises(ToolDeniedError, match="introuvable"):
        maintenance.create_ticket(
            bearer("tech.pompes"),
            draft.equipment_id,
            draft.title,
            draft.description,
            approval("tech.pompes", draft),
        )


# --- HTTP: FastMCP server + langchain-mcp-adapters client --------------------------------------


@pytest.fixture(scope="module")
def mcp_url(catalog: Catalog) -> Iterator[str]:
    server = build_server(make_maintenance_service(catalog), "127.0.0.1", 0)
    config = uvicorn.Config(
        server.streamable_http_app(), host="127.0.0.1", port=0, log_level="warning"
    )
    http = uvicorn.Server(config)
    thread = threading.Thread(target=http.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not http.started and time.monotonic() < deadline:
        time.sleep(0.02)
    port = http.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/mcp"
    http.should_exit = True
    thread.join(5)


def client(url: str, user_id: str, budget: RequestBudget | None = None) -> McpMaintenance:
    budget = budget or RequestBudget.from_settings(load_settings(environ={}).budgets)
    return McpMaintenance(url, bearer(user_id), LOOPBACK, budget)


def test_the_client_reads_history_over_http(mcp_url: str) -> None:
    history = client(mcp_url, "tech.pompes").history("EQ-PC200-01")
    assert history["equipment_id"] == "EQ-PC200-01"
    assert len(history["interventions"]) == 4


def test_server_refusals_reach_the_client_as_safe_messages(mcp_url: str) -> None:
    with pytest.raises(McpToolError) as refused:
        client(mcp_url, "tech.pompes").history("EQ-CV55-01")
    assert str(refused.value) == NOT_FOUND
    with pytest.raises(McpToolError, match="Jeton d'accès invalide"):
        McpMaintenance(mcp_url, "x.y.z", LOOPBACK, RequestBudget(3, 6, 60)).history("EQ-PC200-01")


def test_create_ticket_over_http_is_idempotent(mcp_url: str) -> None:
    draft = DRAFT.model_copy(update={"equipment_id": "EQ-PC350-01"})
    token = approval("tech.pompes", draft)
    tools = client(mcp_url, "tech.pompes")
    first = tools.create_ticket(draft.equipment_id, draft.title, draft.description, token)
    again = tools.create_ticket(draft.equipment_id, draft.title, draft.description, token)
    assert first["duplicate"] is False and again == {**first, "duplicate": True}


def test_every_mcp_call_counts_in_the_request_budget(mcp_url: str) -> None:
    budget = RequestBudget(max_mcp_calls=2, max_model_calls=6, max_processing_s=60)
    tools = client(mcp_url, "tech.pompes", budget)
    tools.history("EQ-PC200-01")
    tools.open_tickets("EQ-PC200-01")
    with pytest.raises(BudgetExceededError):
        tools.history("EQ-PC200-01")
    assert budget.mcp_calls == 2


def test_an_unreachable_server_is_reported_as_unavailable() -> None:
    tools = McpMaintenance(
        "http://127.0.0.1:9/mcp",
        bearer("tech.pompes"),
        LOOPBACK,
        RequestBudget(3, 6, 60),
        timeout_s=2,
    )
    with pytest.raises(McpUnavailableError):
        tools.history("EQ-PC200-01")


def test_a_server_outside_the_allowlist_is_never_contacted() -> None:
    with pytest.raises(EgressBlockedError):
        McpMaintenance(
            "http://evil.example/mcp", bearer("tech.pompes"), LOOPBACK, RequestBudget(3, 6, 60)
        )
