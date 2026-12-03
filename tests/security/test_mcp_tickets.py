"""Hard rules of V3: MCP authorization (3), approval (4), no side effect before interrupt (5),
metadata-only logs (8), model tools without side effects (D-037), MCP data is data (1)."""

import ast
import asyncio
import datetime as dt
import inspect
import logging
import textwrap
from typing import Any

import pytest
from tests.conftest import TEST_APPROVAL_SECRET, TEST_JWT_SECRET

from maintidoc.agent import tickets
from maintidoc.agent.tools import make_search_tools
from maintidoc.auth.tokens import create_access_token
from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import load_settings
from maintidoc.ingestion.embedders import FakeImageEmbedder, FakeTextEmbedder
from maintidoc.ingestion.pipeline import Stores
from maintidoc.retrieval.rerank import LexicalReranker
from maintidoc.retrieval.retriever import Retriever
from maintidoc.schemas import TicketDraft
from maintidoc.security.approval import create_approval_token
from mcp_maintenance.server import build_server
from mcp_maintenance.service import MaintenanceService, ToolDeniedError

DRAFT = TicketDraft(
    equipment_id="EQ-PC350-02",
    title="EQ-PC350-02 : fuite à la garniture",
    description="Constat : goutte à goutte au niveau de la garniture mécanique.",
)


def bearer(user_id: str) -> str:
    return create_access_token(user_id, TEST_JWT_SECRET, 600)


def approval(user_id: str, draft: TicketDraft = DRAFT, ttl_s: int = 600) -> str:
    return create_approval_token(
        user_id, draft.content_hash(), "e" * 32, TEST_APPROVAL_SECRET, ttl_s
    )


def create(
    service: MaintenanceService, caller: str, token: str, draft: TicketDraft = DRAFT
) -> dict[str, Any]:
    return service.create_ticket(
        bearer(caller), draft.equipment_id, draft.title, draft.description, token
    )


# --- Rule 3: the server authorizes every call from the token, never from an argument ----------


def test_mcp_tools_have_the_exact_signatures_and_no_identity_argument(
    maintenance: MaintenanceService,
) -> None:
    server = build_server(maintenance, "127.0.0.1", 8100)
    listed = asyncio.run(server.list_tools())
    arguments = {t.name: sorted(t.inputSchema["properties"]) for t in listed}
    assert arguments == {
        "get_equipment_history": ["equipment_id"],
        "get_open_tickets": ["equipment_id"],
        "create_ticket": ["approval_token", "description", "equipment_id", "title"],
    }


def test_a_pump_technician_cannot_read_or_write_compressors(
    maintenance: MaintenanceService,
) -> None:
    compressor = DRAFT.model_copy(update={"equipment_id": "EQ-CV75-01"})
    with pytest.raises(ToolDeniedError):
        maintenance.get_equipment_history(bearer("tech.pompes"), "EQ-CV75-01")
    with pytest.raises(ToolDeniedError):
        create(maintenance, "tech.pompes", approval("tech.pompes", compressor), compressor)


def test_an_expired_access_token_is_refused(maintenance: MaintenanceService) -> None:
    expired_token = create_access_token("resp.maintenance", TEST_JWT_SECRET, -10)
    with pytest.raises(ToolDeniedError, match="expiré"):
        maintenance.get_open_tickets(expired_token, "EQ-PC200-01")


# --- Rule 4: approval bound to user + exact content, expiring, single use -----------------------


def test_an_approval_cannot_be_used_by_another_user(maintenance: MaintenanceService) -> None:
    with pytest.raises(ToolDeniedError, match="autre utilisateur"):
        create(maintenance, "resp.maintenance", approval("tech.pompes"))


def test_content_changed_after_approval_is_refused(maintenance: MaintenanceService) -> None:
    changed = DRAFT.model_copy(update={"description": "Remplacer la pompe entière."})
    with pytest.raises(ToolDeniedError, match="diffère"):
        create(maintenance, "tech.pompes", approval("tech.pompes"), changed)


def test_an_expired_approval_is_refused(maintenance: MaintenanceService) -> None:
    token = approval("tech.pompes")
    maintenance.now = lambda: dt.datetime.now(dt.UTC) + dt.timedelta(seconds=601)
    with pytest.raises(ToolDeniedError, match="expiré"):
        create(maintenance, "tech.pompes", token)


def test_a_replayed_approval_never_creates_a_second_ticket(
    maintenance: MaintenanceService,
) -> None:
    token = approval("tech.pompes")
    first = create(maintenance, "tech.pompes", token)
    for _ in range(3):
        assert create(maintenance, "tech.pompes", token) == {**first, "duplicate": True}
    assert len(maintenance.store.open_tickets(DRAFT.equipment_id)) == 1


def test_an_approval_signed_with_another_secret_is_refused(
    maintenance: MaintenanceService,
) -> None:
    forged = create_approval_token(
        "tech.pompes", DRAFT.content_hash(), "e" * 32, "secret-of-the-attacker-0123456789", 600
    )
    with pytest.raises(ToolDeniedError, match="signature"):
        create(maintenance, "tech.pompes", forged)


# --- Rule 5: no side effect before interrupt() ---------------------------------------------------


def node_source(name: str) -> ast.FunctionDef:
    tree = ast.parse(textwrap.dedent(inspect.getsource(tickets.build_ticket_graph)))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def calls_in(node: ast.AST) -> list[str]:
    return [ast.unparse(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)]


def test_the_review_node_calls_nothing_before_interrupt() -> None:
    body = node_source("review").body
    index = next(i for i, s in enumerate(body) if "interrupt" in calls_in(s))
    assert all(calls_in(statement) == [] for statement in body[:index])


def test_create_ticket_is_only_called_in_the_create_node() -> None:
    callers = [
        name
        for name in ("review", "create", "reject")
        if any(c.endswith("create_ticket") for c in calls_in(node_source(name)))
    ]
    assert callers == ["create"]


# --- D-037: the model only gets read-only tools bound to the session user ------------------------


def test_the_model_tools_are_read_only_and_take_no_identity(small_stores: Stores) -> None:
    settings = load_settings(environ={})
    retriever = Retriever(
        small_stores.vectors,
        FakeTextEmbedder(),
        FakeImageEmbedder(),
        LexicalReranker(),
        settings.retrieval,
    )
    tools = make_search_tools(retriever, DEMO_USERS["tech.pompes"], None)
    assert {t.name for t in tools} == {"search_documents", "search_tables", "search_figures"}
    assert all(set(t.args) == {"query"} for t in tools)


# --- Rule 8: the MCP server logs metadata only ----------------------------------------------------


def test_mcp_logs_hold_no_user_id_and_no_content(
    maintenance: MaintenanceService, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="maintidoc.mcp"):
        create(maintenance, "tech.pompes", approval("tech.pompes"))
        maintenance.get_equipment_history(bearer("tech.pompes"), "EQ-PC200-01")
    text = caplog.text
    assert "mcp_tool=create_ticket" in text and "status=ok" in text
    assert "tech.pompes" not in text and "garniture" not in text and "CANARY" not in text
