"""One question, end to end (V1): the agentic multimodal RAG behind `POST /v1/ask`.

    read_intent (rules, no model call)
    -> analyze_photo (1 call, only with a photo)
    -> pre-search policy (risky request, unusable photo: answer without searching)
    -> search graph (the model chooses the read-only tools, 1 or 2 calls)
       + the photo compared with the figures and pages (CLIP image -> image)
    -> fusion (RRF) -> rerank -> selection (threshold, superseded rule, 6 texts + 2 images)
    -> answer_question (answer, verification, one retry, safe downgrade)

Budgets (6 model calls, 60 s) are enforced by `RequestBudget`; when one runs out the answer is
`insufficient_evidence`, never a partial unverified answer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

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
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.agent.tools import make_search_tools
from maintidoc.agent.vision import analyze_photo
from maintidoc.config import Settings
from maintidoc.retrieval.query import build_query
from maintidoc.retrieval.retriever import Evidence, Retriever
from maintidoc.retrieval.search import Hit
from maintidoc.schemas import AgentResponse, AnswerOutput, RunMeta, User, VisualAnalysis
from maintidoc.storage.metadata import MetadataStore
from maintidoc.vlm.base import VLMBackend, VLMResponse

SEARCH_PROMPTS = ("tool_selection", "answer", "evidence_check")


def equipment_filter(intent: Intent, visual: VisualAnalysis | None) -> list[str] | None:
    """Models used as a hard search filter: read on the nameplate, else named in the question."""
    if visual is not None and visual.nameplate_readable and visual.equipment_model:
        return [visual.equipment_model]
    return list(intent.equipment_models) or None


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
        self, question: str, user: User, photo: Image.Image | None, request_id: str
    ) -> tuple[AgentResponse, float]:
        """The response and the GPU seconds reported by the model server (for the logs)."""
        started = time.perf_counter()
        budget = RequestBudget.from_settings(self.settings.budgets)
        responses: list[VLMResponse] = []
        used = ["visual_analysis"] if photo is not None else []
        intent = read_intent(question, user)
        try:
            visual = None
            if photo is not None and not intent.risk:
                visual, calls = analyze_photo(self.backend, self.registry, question, photo, budget)
                responses += calls
            inputs = AnswerInputs(question, user, intent, visual, photo_given=photo is not None)
            output = pre_search_decision(inputs)
            if output is None:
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
        except BudgetExceededError as error:
            output = budget_exceeded(error)
        reranker = self.retriever.reranker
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
        )
        gpu_seconds = sum(r.gpu_seconds or 0.0 for r in responses)
        return AgentResponse(request_id=request_id, output=output, meta=meta), gpu_seconds
