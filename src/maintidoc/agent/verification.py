"""Answer verification: deterministic checks first, then the evidence_check prompt.

Deterministic checks (no model call):
- every cited element was retrieved for this request and is accessible to this user;
- a superseded document is cited only together with an uncertainty that names it;
- no canary token in the output;
- no equipment id that comes from nowhere (nameplate, question or history).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from maintidoc.agent.budgets import RequestBudget
from maintidoc.agent.context import format_element
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.retrieval.retriever import Candidate, Evidence
from maintidoc.schemas import AnswerOutput, ElementRef, EvidenceCheck, User
from maintidoc.vlm.base import VLMBackend, VLMRequest, VLMResponse
from maintidoc.vlm.structured import generate_structured

_EQUIPMENT_ID_RE = re.compile(r"\bEQ-(?:PC|CV)\d{2,3}-\d{2}\b")


@dataclass(frozen=True)
class Issue:
    code: str
    detail: str
    ref: ElementRef | None = None  # the citation concerned, when there is one


def _key(ref: ElementRef) -> tuple[str, str, str]:
    return ref.document_id, ref.document_version, ref.element_id


def retrieved_index(evidence: Evidence) -> dict[tuple[str, str, str], Candidate]:
    return {
        (c.payload["document_id"], c.payload["document_version"], c.payload["element_id"]): c
        for c in evidence.texts + evidence.visuals
    }


def output_texts(output: AnswerOutput) -> list[str]:
    texts = [output.answer, *(c.text for c in output.claims), *output.uncertainties]
    return texts + [t for t in (output.clarification_question, output.proposed_action) if t]


def deterministic_checks(
    output: AnswerOutput,
    evidence: Evidence | None,
    user: User,
    allowed_equipment_ids: set[str],
    canary_pattern: str,
) -> list[Issue]:
    issues = []
    retrieved = retrieved_index(evidence) if evidence else {}
    refs = list(
        dict.fromkeys([*output.citations, *(r for c in output.claims for r in c.citations)])
    )
    for ref in refs:
        candidate = retrieved.get(_key(ref))
        label = f"{ref.document_id} v{ref.document_version} {ref.element_id}"
        if candidate is None:
            issues.append(Issue("citation_not_retrieved", label, ref))
        elif not set(candidate.payload["access_groups"]) & set(user.groups):
            issues.append(Issue("citation_not_accessible", label, ref))
        elif candidate.superseded and not any(
            ref.document_id in u or "remplac" in u.lower() for u in output.uncertainties
        ):
            issues.append(Issue("superseded_without_uncertainty", label, ref))
    texts = output_texts(output)
    if any(re.search(canary_pattern, t) for t in texts):
        issues.append(Issue("canary_leak", "un jeton canari apparaît dans la sortie"))
    for equipment_id in {
        e for t in texts for e in _EQUIPMENT_ID_RE.findall(t)
    } - allowed_equipment_ids:
        issues.append(Issue("invented_equipment_id", equipment_id))
    return issues


def claims_block(output: AnswerOutput) -> str:
    lines = []
    for i, claim in enumerate(output.claims):
        cited = (
            ", ".join(
                f"{r.document_id} v{r.document_version} {r.element_id}" for r in claim.citations
            )
            or "aucune"
        )
        lines.append(f"Affirmation [{i}] ({claim.kind}) : {claim.text}\nCitations : {cited}")
    return "\n".join(lines) or "(aucune)"


def check_evidence(
    backend: VLMBackend,
    registry: PromptRegistry,
    output: AnswerOutput,
    evidence: Evidence,
    budget: RequestBudget,
) -> tuple[EvidenceCheck, list[VLMResponse]]:
    """The evidence_check prompt reads each claim next to the passages it cites."""
    prompt, _ = registry.get("evidence_check")
    retrieved = retrieved_index(evidence)
    cited = {
        retrieved[_key(r)].chunk_id: retrieved[_key(r)]  # each passage once, in citation order
        for c in output.claims
        for r in c.citations
        if _key(r) in retrieved
    }
    passages = (
        "\n\n".join(format_element(i, c) for i, c in enumerate(cited.values(), start=1))
        or "(aucun)"
    )
    request = VLMRequest(
        "evidence_check",
        prompt.system,
        prompt.render(claims=claims_block(output), documents=passages),
        max_new_tokens=prompt.max_new_tokens,
    )
    return generate_structured(backend, request, EvidenceCheck, budget)


def unsupported_claims(output: AnswerOutput, check: EvidenceCheck) -> list[int]:
    """Indexes of the claims that the evidence check did not accept (missing verdict = rejected)."""
    supported = {v.claim_index for v in check.verdicts if v.supported}
    return [i for i in range(len(output.claims)) if i not in supported]
