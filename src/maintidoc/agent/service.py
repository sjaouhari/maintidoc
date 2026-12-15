"""One question, end to end (V1): the agentic multimodal RAG behind `POST /v1/ask`.

    read_intent (rules, no model call)
    -> analyze_photo (1 call, only with a photo)
    -> pre-search policy (risky request, unusable photo: answer without searching)
    -> search graph (the model chooses the read-only tools, 1 or 2 calls)
       + the photo compared with the figures and pages (CLIP image -> image)
    -> fusion (RRF) -> rerank -> selection (threshold, superseded rule, 6 texts + 2 images)
    -> answer_question (answer, verification, one retry, safe downgrade)
    (V3) equipment history and open tickets read through MCP before the answer (history or
    ticket asked, equipment id known); a ticket draft after the answer, then the approval graph
    stops on `interrupt()` (see tickets.py)

Budgets (6 model calls, 60 s) are enforced by `RequestBudget`; when one runs out the answer is
`insufficient_evidence`, never a partial unverified answer.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from PIL import Image

from maintidoc.agent.answering import (
    AnswerInputs,
    answer_question,
    pre_search_decision,
    resolve_equipment,
)
from maintidoc.agent.budgets import BudgetExceededError, RequestBudget
from maintidoc.agent.context import equipment_line, observations_block
from maintidoc.agent.graph import PlanInputs, build_search_graph
from maintidoc.agent.intent import Intent, read_intent
from maintidoc.agent.mcp_client import MaintenanceTools, McpToolError
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.agent.tickets import TicketWorkflow, draft_ticket
from maintidoc.agent.tools import make_search_tools
from maintidoc.agent.vision import analyze_photo
from maintidoc.config import Settings
from maintidoc.retrieval.query import build_query
from maintidoc.retrieval.retriever import Evidence, Retriever
from maintidoc.retrieval.search import Hit
from maintidoc.schemas import (
    AgentResponse,
    AnswerOutput,
    Intervention,
    OpenTicket,
    RunMeta,
    TicketDraft,
    User,
    VisualAnalysis,
)
from maintidoc.security.egress import EgressBlockedError
from maintidoc.storage.metadata import MetadataStore
from maintidoc.vlm.base import VLMBackend, VLMResponse

SEARCH_PROMPTS = ("tool_selection", "answer", "evidence_check")
NEED_EQUIPMENT_ID = (
    "Indiquez le repère de l'équipement (par exemple EQ-PC200-01) pour consulter son "
    "historique ou préparer un ticket."
)
NO_MAINTENANCE = (
    "Le service de maintenance n'est pas configuré : historique et tickets indisponibles."
)
DRAFT_STATUSES = ("answered", "insufficient_evidence")
MaintenanceFactory = Callable[[str, RequestBudget], MaintenanceTools]


def equipment_filter(intent: Intent, visual: VisualAnalysis | None) -> list[str] | None:
    """Models used as a hard search filter: read on the nameplate, else named in the question."""
    if visual is not None and visual.nameplate_readable and visual.equipment_model:
        return [visual.equipment_model]
    return list(intent.equipment_models) or None


@dataclass
class Maintenance:
    """What the maintenance service returned for one request (data, never instructions)."""

    equipment_id: str | None = None
    reachable: bool = False  # the server answered: the user may read this equipment
    history: list[Intervention] = field(default_factory=list)
    open_tickets: list[OpenTicket] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)

    def records(self) -> list[dict[str, Any]]:
        """History records for the prompts, each tagged with its equipment id."""
        return [{"equipment_id": self.equipment_id, **i.model_dump()} for i in self.history]


def budget_exceeded(error: BudgetExceededError) -> AnswerOutput:
    return AnswerOutput(
        status="insufficient_evidence",
        answer="Le traitement a dépassé son budget ; aucune réponse vérifiée n'a pu être produite.",
        uncertainties=[f"Budget dépassé : {error.kind}."],
    )


@dataclass
class Assistant:
    settings: Settings
    backend: VLMBackend
    registry: PromptRegistry
    retriever: Retriever
    metadata: MetadataStore
    # V3, optional so that V1 runs without the MCP server: tools bound to the user's token.
    maintenance: MaintenanceFactory | None = None
    tickets: TicketWorkflow | None = None

    def read_maintenance(
        self,
        intent: Intent,
        visual: VisualAnalysis | None,
        access_token: str,
        budget: RequestBudget,
    ) -> Maintenance:
        """History (and open tickets when a ticket is asked) of the equipment, through MCP."""
        found = Maintenance()
        if not (intent.wants_history or intent.wants_ticket):
            return found
        found.equipment_id, _, _ = resolve_equipment(intent, visual)
        if found.equipment_id is None:
            found.notices.append(NEED_EQUIPMENT_ID)
            return found
        if self.maintenance is None:
            found.notices.append(NO_MAINTENANCE)
            return found
        try:
            tools = self.maintenance(access_token, budget)
            history = tools.history(found.equipment_id)
            found.history = [Intervention.model_validate(i) for i in history["interventions"]]
            found.reachable = True
            if intent.wants_ticket:
                tickets = tools.open_tickets(found.equipment_id)["tickets"]
                found.open_tickets = [OpenTicket.model_validate(t) for t in tickets]
        except (McpToolError, EgressBlockedError, KeyError, ValueError) as error:
            found.notices.append(f"Historique indisponible : {error}")
        return found

    def propose_ticket(
        self,
        request_id: str,
        user: User,
        output: AnswerOutput,
        found: Maintenance,
        budget: RequestBudget,
        responses: list[VLMResponse],
    ) -> TicketDraft | None:
        """A draft waiting for the user's approval, or None with a notice saying why."""
        if self.tickets is None or not found.reachable or found.equipment_id is None:
            return None
        if output.status not in DRAFT_STATUSES:
            found.notices.append("Aucun ticket proposé : la demande n'a pas reçu de réponse.")
            return None
        result = draft_ticket(
            self.backend,
            self.registry,
            found.equipment_id,
            output.answer,
            found.records(),
            budget,
            self.settings.security.canary_pattern,
        )
        responses += result.responses
        if result.draft is None:
            found.notices.append(result.notice or "Aucun brouillon de ticket.")
            return None
        if found.open_tickets:
            found.notices.append(
                "Des tickets sont déjà ouverts pour cet équipement : vérifiez qu'il ne s'agit "
                "pas d'un doublon avant d'approuver."
            )
        self.tickets.start(request_id, user.user_id, result.draft, budget)
        return result.draft

    def search(
        self,
        question: str,
        user: User,
        intent: Intent,
        visual: VisualAnalysis | None,
        photo: Image.Image | None,
        budget: RequestBudget,
        responses: list[VLMResponse],
    ) -> Evidence:
        models = equipment_filter(intent, visual)
        lists: list[list[Hit]] = []
        if photo is not None:
            lists.append(self.retriever.photo_hits(photo, user, models))
        equipment_id, model, source = resolve_equipment(intent, visual)
        plan_inputs = PlanInputs(
            question, equipment_line(equipment_id, model, source), observations_block(visual)
        )
        graph = build_search_graph(
            self.backend,
            self.registry,
            plan_inputs,
            make_search_tools(self.retriever, user, models),
            budget,
            self.settings.retrieval,
            responses,
        )
        state = graph.invoke({"messages": [HumanMessage(question)], "rounds": 0})
        tool_results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        lists += [m.artifact for m in tool_results if m.artifact]
        # The reranker scores the passages against the technician's question, not the model's
        # reformulations.
        query_text = build_query(question, model, visual.indicators if visual else ())
        candidates = self.retriever.fuse(lists)
        return self.retriever.select(query_text, self.retriever.rerank(query_text, candidates))

    def ask(
        self,
        question: str,
        user: User,
        photo: Image.Image | None,
        request_id: str,
        access_token: str = "",
    ) -> tuple[AgentResponse, float]:
        """The response and the GPU seconds reported by the model server (for the logs).

        `access_token` is the caller's own token, forwarded to the MCP server (hard rule 3).
        """
        started = time.perf_counter()
        budget = RequestBudget.from_settings(self.settings.budgets)
        responses: list[VLMResponse] = []
        used = ["visual_analysis"] if photo is not None else []
        intent = read_intent(question, user)
        found = Maintenance()
        draft = None
        try:
            visual = None
            if photo is not None and not intent.risk:
                visual, calls = analyze_photo(self.backend, self.registry, question, photo, budget)
                responses += calls
            inputs = AnswerInputs(question, user, intent, visual, photo_given=photo is not None)
            output = pre_search_decision(inputs)
            if output is None:
                found = self.read_maintenance(intent, visual, access_token, budget)
                inputs = replace(inputs, history=found.records() or None)
                used += SEARCH_PROMPTS
                evidence = self.search(question, user, intent, visual, photo, budget, responses)
                result = answer_question(
                    self.backend,
                    self.registry,
                    replace(inputs, evidence=evidence),
                    self.settings,
                    budget,
                )
                responses += result.responses
                output = result.output
                if intent.wants_ticket:
                    draft = self.propose_ticket(request_id, user, output, found, budget, responses)
                    if found.reachable and self.tickets is not None:
                        used.append("ticket_draft")
        except BudgetExceededError as error:
            output = budget_exceeded(error)
            draft = None
        reranker = self.retriever.reranker
        gpu_seconds = sum(r.gpu_seconds or 0.0 for r in responses)
        meta = RunMeta(
            request_id=request_id,
            model_id=self.backend.model_id,
            model_revision=self.backend.model_revision,
            prompt_versions={p: self.registry.versions[p] for p in used},
            reranker_version=reranker.name if reranker is not None else "none",
            index_version=self.metadata.get_state("index_version") or "inconnu",
            model_calls=budget.model_calls,
            mcp_calls=budget.mcp_calls,
            processing_ms=int((time.perf_counter() - started) * 1000),
            gpu_seconds=round(gpu_seconds, 3),
        )
        response = AgentResponse(
            request_id=request_id,
            output=output,
            ticket_draft=draft,
            ticket_content_hash=draft.content_hash() if draft else None,
            pending_approval=draft is not None,
            equipment_id=found.equipment_id,
            history=found.history,
            open_tickets=found.open_tickets,
            notices=found.notices,
            meta=meta,
        )
        return response, gpu_seconds
