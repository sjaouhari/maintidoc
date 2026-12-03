"""MCP client of the agent (L3.3): langchain-mcp-adapters over streamable HTTP.

One client per request, carrying the user's access token in the `Authorization` header: the
server authorizes every call itself (hard rule 3), the agent never passes a user id. Each call
counts in the request budget (at most 3 MCP calls, brief §9) and the HTTP client only reaches
allowlisted hosts (hard rule 9). Tool results are data, never instructions (hard rule 1).
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import timedelta
from typing import Any, Protocol

import httpx
from langchain_mcp_adapters.client import MultiServerMCPClient

from maintidoc.agent.budgets import RequestBudget
from maintidoc.security.egress import EgressBlockedError, host_of

SERVER = "maintenance"
_TOOL_ERROR_PREFIX = re.compile(r"^Error executing tool \w+: ")


class McpToolError(Exception):
    """The server refused the call or could not be reached; the message is safe to show."""


class McpUnavailableError(McpToolError):
    """The server could not be reached (network, timeout, protocol)."""


class MaintenanceTools(Protocol):
    def history(self, equipment_id: str) -> dict[str, Any]: ...

    def open_tickets(self, equipment_id: str) -> dict[str, Any]: ...

    def create_ticket(
        self, equipment_id: str, title: str, description: str, approval_token: str
    ) -> dict[str, Any]: ...


def guarded_factory(allowed: frozenset[str]) -> Any:
    """httpx client factory for the MCP transport: allowlisted hosts only, no redirects."""

    async def check_host(request: httpx.Request) -> None:
        if request.url.host.lower() not in allowed:
            raise EgressBlockedError(f"sortie réseau interdite vers {request.url.host}")

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx.Timeout | None = None,
        auth: httpx.Auth | None = None,
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers=headers,
            timeout=timeout or httpx.Timeout(20.0),
            auth=auth,
            follow_redirects=False,
            event_hooks={"request": [check_host]},
        )

    return factory


def result_data(result: Any) -> dict[str, Any]:
    """The tool's JSON result; an error result becomes McpToolError with the server's message."""
    texts = [getattr(block, "text", "") for block in result.content or []]
    if result.isError:
        message = _TOOL_ERROR_PREFIX.sub("", " ".join(t for t in texts if t))
        raise McpToolError(message or "outil MCP en erreur")
    if isinstance(result.structuredContent, dict):
        data = result.structuredContent.get("result", result.structuredContent)
        if isinstance(data, dict):
            return data
    try:
        parsed = json.loads("".join(texts))
    except ValueError as error:
        raise McpToolError("réponse MCP illisible") from error
    if not isinstance(parsed, dict):
        raise McpToolError("réponse MCP inattendue")
    return parsed


class McpMaintenance:
    def __init__(
        self,
        url: str,
        access_token: str,
        allowed_hosts: frozenset[str],
        budget: RequestBudget,
        timeout_s: float = 20.0,
    ) -> None:
        if host_of(url) not in allowed_hosts:
            raise EgressBlockedError(f"serveur MCP hors liste autorisée : {host_of(url)}")
        self.budget = budget
        self._connection: dict[str, Any] = {
            "transport": "streamable_http",
            "url": url,
            "headers": {"Authorization": f"Bearer {access_token}"},
            "timeout": timedelta(seconds=timeout_s),
            "sse_read_timeout": timedelta(seconds=timeout_s),
            "httpx_client_factory": guarded_factory(allowed_hosts),
        }

    async def _acall(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        client = MultiServerMCPClient({SERVER: self._connection})  # type: ignore[dict-item]
        async with client.session(SERVER) as session:
            result = await session.call_tool(tool, arguments)
        return result_data(result)

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.budget.consume_mcp_call()
        try:
            return asyncio.run(self._acall(tool, arguments))
        except McpToolError:
            raise
        except Exception as error:  # transport errors arrive wrapped in exception groups
            raise McpUnavailableError("service de maintenance injoignable") from error

    def history(self, equipment_id: str) -> dict[str, Any]:
        return self.call("get_equipment_history", {"equipment_id": equipment_id})

    def open_tickets(self, equipment_id: str) -> dict[str, Any]:
        return self.call("get_open_tickets", {"equipment_id": equipment_id})

    def create_ticket(
        self, equipment_id: str, title: str, description: str, approval_token: str
    ) -> dict[str, Any]:
        return self.call(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_token": approval_token,
            },
        )
