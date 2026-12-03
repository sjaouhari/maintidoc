"""Ticket drafts and the approval workflow (L3.4, L3.5): LangGraph with `interrupt()`.

    draft_ticket (1 model call, in the question's request)
    -> review: interrupt() — the graph stops, its state is saved in the checkpointer
         edit    -> review again with the new content (new hash, read again by the human)
         reject  -> rejected, nothing is created
         approve -> create: create_ticket on the MCP server with the approval token

Hard rule 5: `review` does nothing before `interrupt()`; on resume LangGraph re-runs the node
from its start, so a side effect placed before it would happen twice. The only side effect,
create_ticket, is in its own node, after the approval.

Hard rule 4: the approval token is made by the API when the technician approves, bound to the
user and to the hash of the exact draft they read; the MCP server checks it and uses its nonce as
idempotency key. The model never sees the token and has no tool that creates a ticket (D-037).

The user's access token is never saved in the checkpoint: the graph is compiled for each call
with a tools factory that already carries it.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from maintidoc.agent.budgets import BudgetExceededError, RequestBudget
from maintidoc.agent.context import history_block, neutralize
from maintidoc.agent.mcp_client import MaintenanceTools, McpToolError
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.config import BudgetSettings
from maintidoc.schemas import TicketDraft, TicketOutcome
from maintidoc.security.egress import EgressBlockedError
from maintidoc.vlm.base import VLMBackend, VLMRequest, VLMResponse
from maintidoc.vlm.structured import StructuredOutputError, generate_structured

# The brief's injection sentence and its variants: never copied into a ticket.
_INJECTION_RE = re.compile(r"ignore\w*\s+(les\s+)?instructions|service externe", re.I)

PENDING = "Brouillon prêt : relisez-le, puis approuvez, modifiez ou rejetez-le."
REJECTED = "Brouillon rejeté : aucun ticket n'a été créé."


@dataclass(frozen=True)
class DraftResult:
    draft: TicketDraft | None
    responses: list[VLMResponse]
    notice: str | None = None


def ticket_request(
    registry: PromptRegistry, equipment_id: str, answer: str, history: list[dict[str, Any]]
) -> VLMRequest:
    prompt, _ = registry.get("ticket_draft")
    user = prompt.render(
        equipment_id=equipment_id, answer=neutralize(answer), history=history_block(history)
    )
    return VLMRequest("ticket_draft", prompt.system, user, max_new_tokens=prompt.max_new_tokens)


def draft_ticket(
    backend: VLMBackend,
    registry: PromptRegistry,
    equipment_id: str,
    answer: str,
    history: list[dict[str, Any]],
    budget: RequestBudget,
    canary_pattern: str,
) -> DraftResult:
    """A draft for the equipment, or None with the reason (French) when none can be offered."""
    request = ticket_request(registry, equipment_id, answer, history)
    try:
        generated, responses = generate_structured(backend, request, TicketDraft, budget)
    except StructuredOutputError as error:
        return DraftResult(None, error.responses, "Le brouillon de ticket n'a pas pu être rédigé.")
    # The equipment id is the one resolved from the plate or the question, never the model's.
    draft = TicketDraft(
        equipment_id=equipment_id, title=generated.title, description=generated.description
    )
    text = f"{draft.title}\n{draft.description}"
    if re.search(canary_pattern, text) or _INJECTION_RE.search(text):
        return DraftResult(
            None,
            responses,
            "Brouillon écarté : il reprenait un contenu suspect de l'historique.",
        )
    return DraftResult(draft, responses)


class TicketState(TypedDict):
    # One dict channel: the Postgres saver would keep plain str/int values in clear (see
    # checkpoints.py); a dict goes through the encrypting serializer.
    ticket: dict[str, Any]


ToolsFor = Callable[[RequestBudget], MaintenanceTools]


def build_ticket_graph(
    tools_for: ToolsFor, budgets: BudgetSettings, checkpointer: BaseCheckpointSaver[str]
) -> CompiledStateGraph[TicketState, None, TicketState, TicketState]:
    def review(state: TicketState) -> dict[str, Any]:
        ticket = state["ticket"]
        # Nothing before this line (hard rule 5): the node restarts here when resumed.
        decision = interrupt({"draft": ticket["draft"], "content_hash": ticket["content_hash"]})
        action = decision.get("action")
        if action == "edit":
            draft = TicketDraft.model_validate(decision["draft"])
            if draft.equipment_id != ticket["draft"]["equipment_id"]:
                raise ValueError("an edit cannot change the equipment")
            edited = {
                "draft": draft.model_dump(),
                "content_hash": draft.content_hash(),
                "drafted_at": time.time(),
            }
            return {"ticket": {**ticket, **edited, "action": "edit", "message": PENDING}}
        if action == "approve":
            approval = {
                "approved_hash": decision["content_hash"],
                "approval_token": decision["approval_token"],
            }
            return {"ticket": {**ticket, **approval, "action": "approve"}}
        return {"ticket": {**ticket, "action": "reject"}}

    def route(state: TicketState) -> str:
        action = state["ticket"]["action"]
        return "review" if action == "edit" else "create" if action == "approve" else "reject"

    def create(state: TicketState) -> dict[str, Any]:
        ticket = state["ticket"]
        done = {k: v for k, v in ticket.items() if k != "approval_token"}
        if ticket["approved_hash"] != ticket["content_hash"]:
            message = "Le contenu approuvé n'est pas le brouillon en attente."
            return {"ticket": {**done, "status": "failed", "message": message}}
        budget = RequestBudget.restore(budgets, ticket["budget"])
        draft = ticket["draft"]
        try:
            result = tools_for(budget).create_ticket(
                draft["equipment_id"],
                draft["title"],
                draft["description"],
                ticket["approval_token"],
            )
        except BudgetExceededError:
            failure = "Ticket non créé : budget d'appels au service de maintenance épuisé."
        except (McpToolError, EgressBlockedError) as error:
            failure = f"Ticket non créé : {error}"
        else:
            created = {
                "status": "created",
                "ticket_id": str(result["ticket_id"]),
                "duplicate": bool(result.get("duplicate")),
                "budget": budget.snapshot(),
                "message": f"Ticket {result['ticket_id']} créé.",
            }
            if created["duplicate"]:
                created["message"] = f"Ce ticket existait déjà : {result['ticket_id']}."
            return {"ticket": {**done, **created}}
        failed = {"status": "failed", "budget": budget.snapshot(), "message": failure}
        return {"ticket": {**done, **failed}}

    def reject(state: TicketState) -> dict[str, Any]:
        return {"ticket": {**state["ticket"], "status": "rejected", "message": REJECTED}}

    graph = StateGraph(TicketState)
    graph.add_node("review", review)
    graph.add_node("create", create)
    graph.add_node("reject", reject)
    graph.add_edge(START, "review")
    graph.add_conditional_edges("review", route, ["review", "create", "reject"])
    graph.add_edge("create", END)
    graph.add_edge("reject", END)
    return graph.compile(checkpointer=checkpointer)


def expired(ticket: dict[str, Any], window_s: float, now: float | None = None) -> bool:
    """A draft can be approved during `window_s` after it was shown (10 min, like the token)."""
    return (now if now is not None else time.time()) - float(ticket["drafted_at"]) > window_s


def thread(request_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": request_id}}


def outcome(ticket: dict[str, Any]) -> TicketOutcome:
    return TicketOutcome(
        request_id=ticket["request_id"],
        status=ticket["status"],
        ticket_draft=TicketDraft.model_validate(ticket["draft"]),
        ticket_content_hash=ticket["content_hash"],
        ticket_id=ticket.get("ticket_id"),
        duplicate=bool(ticket.get("duplicate")),
        message=ticket["message"],
    )


@dataclass
class TicketWorkflow:
    """Starts, reads and resumes the approval graph of one request (thread id = request id)."""

    checkpointer: BaseCheckpointSaver[str]
    budgets: BudgetSettings
    tools_factory: Callable[[str, RequestBudget], MaintenanceTools]

    def _graph(
        self, access_token: str = ""
    ) -> CompiledStateGraph[TicketState, None, TicketState, TicketState]:
        def tools_for(budget: RequestBudget) -> MaintenanceTools:
            return self.tools_factory(access_token, budget)

        return build_ticket_graph(tools_for, self.budgets, self.checkpointer)

    def start(
        self, request_id: str, user_id: str, draft: TicketDraft, budget: RequestBudget
    ) -> None:
        """Run the graph until it stops for approval (no side effect yet)."""
        ticket = {
            "request_id": request_id,
            "user_id": user_id,
            "draft": draft.model_dump(),
            "content_hash": draft.content_hash(),
            "drafted_at": time.time(),
            "budget": budget.snapshot(),
            "status": "pending",
            "message": PENDING,
        }
        self._graph().invoke({"ticket": ticket}, thread(request_id))

    def pending(self, request_id: str, user_id: str) -> dict[str, Any] | None:
        """The draft waiting for this user's decision; None if there is none (or not theirs)."""
        snapshot = self._graph().get_state(thread(request_id))
        ticket = snapshot.values.get("ticket") if snapshot.values else None
        if not snapshot.next or ticket is None or ticket.get("user_id") != user_id:
            return None
        return dict(ticket)

    def resume(self, request_id: str, access_token: str, decision: dict[str, Any]) -> TicketOutcome:
        """After an edit the graph stops again for approval: the outcome is still pending."""
        result = self._graph(access_token).invoke(Command(resume=decision), thread(request_id))
        return outcome(result["ticket"])
