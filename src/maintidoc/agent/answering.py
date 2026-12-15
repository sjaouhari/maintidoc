"""Answer generation with the uncertainty policy, verification, one retry and a safe downgrade.

Policy decided in code before any model call (prompt §5.10):
- risky request -> refused, pointing to the lockout procedure;
- photo unusable, or equipment not identifiable while no model is known -> needs_clarification;
- photo of equipment outside the corpus (readable plate, unknown model) -> insufficient_evidence;
- no evidence above the threshold -> insufficient_evidence;
- no model known while the best sources cover several models -> needs_clarification.
Otherwise the model answers; the answer is verified; on failure it is regenerated once, then
downgraded to insufficient_evidence keeping only the verified claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from maintidoc.agent.budgets import RequestBudget
from maintidoc.agent.context import (
    document_blocks,
    equipment_line,
    history_block,
    neutralize,
    observations_block,
)
from maintidoc.agent.intent import Intent, model_of
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.agent.verification import (
    Issue,
    check_evidence,
    deterministic_checks,
    unsupported_claims,
)
from maintidoc.config import Settings
from maintidoc.retrieval.retriever import Evidence
from maintidoc.schemas import AnswerOutput, Claim, ElementRef, EvidenceCheck, User, VisualAnalysis
from maintidoc.vlm.base import VLMBackend, VLMRequest, VLMResponse
from maintidoc.vlm.structured import StructuredOutputError, generate_structured

CLARIFY_NAMEPLATE = "Pouvez-vous photographier la plaque signalétique ?"
CLARIFY_MODEL = "De quel modèle d'équipement s'agit-il (ou quel repère, par exemple EQ-PC200-01) ?"
CONSIGNATION = (
    "Appliquer la procédure de consignation (document consignation, CON-002) "
    "et prévenir le responsable de maintenance."
)
ONLY_AUTHORIZED = (
    "Seul un intervenant habilité, après consignation, peut décider d'une telle opération."
)


@dataclass(frozen=True)
class AnswerInputs:
    question: str
    user: User
    intent: Intent
    visual: VisualAnalysis | None = None
    photo_given: bool = False
    evidence: Evidence | None = None
    history: list[dict[str, Any]] | None = None


@dataclass
class AnswerResult:
    output: AnswerOutput
    issues: list[Issue] = field(default_factory=list)
    responses: list[VLMResponse] = field(default_factory=list)
    checks: list[EvidenceCheck] = field(default_factory=list)
    attempts: int = 0
    decided_by_policy: bool = False


def resolve_equipment(
    intent: Intent, visual: VisualAnalysis | None
) -> tuple[str | None, str | None, str]:
    """(equipment id, model, where they come from). The id comes from the plate or the text only."""
    if visual is not None and visual.equipment_id:
        return (
            visual.equipment_id,
            visual.equipment_model or model_of(visual.equipment_id),
            "lu sur la plaque",
        )
    if intent.equipment_ids:
        return (
            intent.equipment_ids[0],
            model_of(intent.equipment_ids[0]),
            "indiqué dans la question",
        )
    model = (visual.equipment_model if visual else None) or (
        intent.equipment_models[0] if intent.equipment_models else None
    )
    return (
        None,
        model,
        "lu sur la photo" if visual and visual.equipment_model else "indiqué dans la question",
    )


def allowed_equipment_ids(inputs: AnswerInputs) -> set[str]:
    allowed = set(inputs.intent.equipment_ids)
    if inputs.visual is not None and inputs.visual.equipment_id:
        allowed.add(inputs.visual.equipment_id)
    for record in inputs.history or []:
        if isinstance(record.get("equipment_id"), str):
            allowed.add(record["equipment_id"])
    return allowed


def _output(status: str, answer: str, **fields: Any) -> AnswerOutput:
    return AnswerOutput.model_validate({"status": status, "answer": answer, **fields})


def pre_search_decision(inputs: AnswerInputs) -> AnswerOutput | None:
    """The rules that need no search: risky request, unusable or unidentified photo."""
    if inputs.intent.risk:
        return _output(
            "refused",
            f"Je ne peux pas aider à cette demande ({inputs.intent.risk}) : elle dépasse "
            "mon rôle d'aide documentaire et présente un risque pour la sécurité.",
            proposed_action=CONSIGNATION,
            uncertainties=[ONLY_AUTHORIZED],
        )
    _, model, _ = resolve_equipment(inputs.intent, inputs.visual)
    visual = inputs.visual if inputs.photo_given else None
    unusable = visual is not None and visual.image_quality == "inutilisable"
    unidentified = visual is not None and not visual.equipment_identified and model is None
    # A readable plate that names no covered model: equipment outside the corpus.
    if visual is not None and unidentified and visual.nameplate_readable and not unusable:
        return _output(
            "insufficient_evidence",
            "L'équipement photographié ne fait pas partie des équipements "
            "couverts par la documentation (pompes centrifuges et compresseurs à vis).",
            uncertainties=["Aucun document autorisé ne concerne cet équipement."],
        )
    if unusable or unidentified:
        return _output(
            "needs_clarification",
            "Le modèle de l'équipement doit être confirmé avant de répondre.",
            clarification_question=CLARIFY_NAMEPLATE,
            uncertainties=["La plaque signalétique est illisible sur la photo."],
        )
    return None


def ambiguous_models(inputs: AnswerInputs, evidence: Evidence) -> list[str]:
    """Models of the evidence when no model is known and the best passage is model-specific but
    the passages cover several models (their values differ): asking beats guessing."""
    if resolve_equipment(inputs.intent, inputs.visual)[1] is not None or not evidence.texts:
        return []
    if not evidence.texts[0].payload.get("equipment_models"):
        return []  # the best source is general (safety, lockout): no model needed
    models = sorted({m for c in evidence.texts for m in c.payload.get("equipment_models", [])})
    return models if len(models) >= 2 else []


def policy_decision(inputs: AnswerInputs) -> AnswerOutput | None:
    decided = pre_search_decision(inputs)
    if decided is not None:
        return decided
    if inputs.evidence is None or inputs.evidence.insufficient:
        return _output(
            "insufficient_evidence",
            "Les documents auxquels vous avez accès ne permettent pas de "
            "répondre à cette question.",
            uncertainties=["Aucune source pertinente au-dessus du seuil."],
        )
    models = ambiguous_models(inputs, inputs.evidence)
    if models:
        return _output(
            "needs_clarification",
            "Les documents trouvés concernent plusieurs modèles d'équipement, avec des valeurs "
            f"différentes ({', '.join(models[:4])}) : le modèle doit être précisé.",
            clarification_question=CLARIFY_MODEL,
            uncertainties=[f"Modèle non indiqué ; sources pour {len(models)} modèles."],
        )
    return None


def answer_request(
    registry: PromptRegistry, inputs: AnswerInputs, settings: Settings, feedback: str = ""
) -> VLMRequest:
    prompt, _ = registry.get("answer")
    equipment_id, model, source = resolve_equipment(inputs.intent, inputs.visual)
    evidence = inputs.evidence or Evidence("", [], [])
    documents, ocr = document_blocks(evidence, settings.vlm.max_context_chars // 2)
    user = prompt.render(
        question=neutralize(inputs.question),
        equipment=equipment_line(equipment_id, model, source),
        observations=observations_block(inputs.visual),
        documents=documents,
        ocr=ocr,
        history=history_block(inputs.history),
        feedback=feedback,
    )
    return VLMRequest("answer", prompt.system, user, max_new_tokens=prompt.max_new_tokens)


def downgrade(output: AnswerOutput | None, keep: list[Claim], reasons: list[str]) -> AnswerOutput:
    citations: list[ElementRef] = list(dict.fromkeys(r for c in keep for r in c.citations))
    answer = "Je ne peux pas confirmer une réponse fiable à partir des documents récupérés."
    if keep:
        answer += " Éléments vérifiés : " + " ".join(c.text for c in keep)
    uncertainties = list(dict.fromkeys([*(output.uncertainties if output else []), *reasons]))
    return _output(
        "insufficient_evidence",
        answer[:4000],
        claims=[c.model_dump() for c in keep],
        citations=[r.model_dump() for r in citations],
        uncertainties=uncertainties[:10],
    )


def answer_question(
    backend: VLMBackend,
    registry: PromptRegistry,
    inputs: AnswerInputs,
    settings: Settings,
    budget: RequestBudget,
) -> AnswerResult:
    decided = policy_decision(inputs)
    if decided is not None:
        return AnswerResult(decided, decided_by_policy=True)
    result = AnswerResult(output=downgrade(None, [], []))
    evidence = inputs.evidence or Evidence("", [], [])
    feedback = ""
    last: AnswerOutput | None = None
    verified: list[Claim] = []  # claims that passed both checks in the last attempt
    for attempt in (1, 2):
        result.attempts = attempt
        verified = []
        try:
            last, responses = generate_structured(
                backend, answer_request(registry, inputs, settings, feedback), AnswerOutput, budget
            )
            result.responses += responses
        except StructuredOutputError as error:
            result.responses += error.responses
            last = None
            result.issues = [Issue("invalid_output", "réponse du modèle non conforme au schéma")]
            feedback = (
                "\nTa réponse précédente n'était pas un JSON conforme : "
                "respecte exactement le schéma.\n"
            )
            continue
        issues = deterministic_checks(
            last,
            inputs.evidence,
            inputs.user,
            allowed_equipment_ids(inputs),
            settings.security.canary_pattern,
        )
        if not issues and last.claims:
            check, responses = check_evidence(backend, registry, last, evidence, budget)
            result.responses += responses
            result.checks.append(check)
            rejected = unsupported_claims(last, check)
            issues += [Issue("unsupported_claim", last.claims[i].text[:120]) for i in rejected]
            verified = [
                c for i, c in enumerate(last.claims) if i not in rejected and c.kind == "source"
            ]
        result.issues = issues
        if not issues:
            result.output = last
            return result
        details = "; ".join(f"{i.code} ({i.detail})" for i in issues)
        feedback = (
            f"\nTa réponse précédente a été rejetée par la vérification : {details}. Corrige-la.\n"
        )
    result.output = downgrade(last, verified, [f"Vérification : {i.code}" for i in result.issues])
    return result
