"""P6: every row of the uncertainty policy, and the verification paths, with mock fixtures."""

import json
from typing import Any

import pytest

from maintidoc.agent.answering import (
    CLARIFY_MODEL,
    CLARIFY_NAMEPLATE,
    AnswerInputs,
    answer_question,
)
from maintidoc.agent.budgets import BudgetExceededError, RequestBudget
from maintidoc.agent.intent import read_intent
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.auth.users import DEMO_USERS
from maintidoc.config import load_settings
from maintidoc.retrieval.retriever import Candidate, Evidence
from maintidoc.schemas import VisualAnalysis
from maintidoc.vlm.mock import MockBackend

SETTINGS = load_settings(environ={})
REGISTRY = PromptRegistry(SETTINGS.prompts)
PUMPS = DEMO_USERS["tech.pompes"]


def cand(
    doc: str,
    version: str,
    page: int,
    element: str,
    *,
    status: str = "current",
    groups: tuple[str, ...] = ("maint_pompes",),
    text: str = "texte",
    kind: str = "paragraph",
) -> Candidate:
    payload = {
        "document_id": doc,
        "document_version": version,
        "page": page,
        "element_id": element,
        "element_type": kind,
        "doc_status": status,
        "document_title": doc,
        "text": text,
        "source": "native",
        "access_groups": list(groups),
    }
    return Candidate(f"{doc}@{version}#{element}", payload, 0.01, 0.9)


TABLE = cand(
    "depannage_pc200", "2.1", 2, "table_2_1", text="A01 TEMP orange allumé fixe : paliers ≥ 80 °C"
)
NOTE = cand("note_technique_pc350", "1.0", 1, "para_1_3", text="Seuil TEMP orange PC-350 : 82 °C")
GUIDE_350 = cand("depannage_pc350", "2.1", 2, "table_2_1", text="Seuil TEMP orange PC-350 : 85 °C")
OLD = cand(
    "depannage_cv75",
    "1.0",
    3,
    "para_3_4",
    status="superseded",
    groups=("maint_compresseurs",),
    text="A07 SERVICE clignotant : appoint de 4,5 L",
)
EVIDENCE = Evidence("q", [TABLE], [])


def ref(c: Candidate) -> dict[str, Any]:
    p = c.payload
    return {
        "document_id": p["document_id"],
        "document_version": p["document_version"],
        "page": p["page"],
        "element_id": p["element_id"],
    }


def answer_json(
    claims: list[tuple[str, list[Candidate]]],
    status: str = "answered",
    uncertainties: list[str] | None = None,
    answer: str = "Le voyant indique 80 °C.",
) -> str:
    refs = [ref(c) for _, cs in claims for c in cs]
    return json.dumps(
        {
            "status": status,
            "answer": answer,
            "claims": [
                {"text": t, "kind": "source", "citations": [ref(c) for c in cs]} for t, cs in claims
            ],
            "citations": list({json.dumps(r, sort_keys=True): r for r in refs}.values()),
            "uncertainties": uncertainties or [],
            "clarification_question": None,
            "proposed_action": None,
        },
        ensure_ascii=False,
    )


def all_supported(n: int) -> str:
    return json.dumps({"verdicts": [{"claim_index": i, "supported": True} for i in range(n)]})


def run(
    question: str,
    backend: MockBackend,
    *,
    evidence: Evidence | None = EVIDENCE,
    visual: VisualAnalysis | None = None,
    user: Any = PUMPS,
    history: Any = None,
) -> Any:
    inputs = AnswerInputs(
        question,
        user,
        read_intent(question, user),
        visual=visual,
        photo_given=visual is not None,
        evidence=evidence,
        history=history,
    )
    return answer_question(
        backend, REGISTRY, inputs, SETTINGS, RequestBudget.from_settings(SETTINGS.budgets)
    )


def visual(**overrides: Any) -> VisualAnalysis:
    fields: dict[str, Any] = {
        "image_quality": "bonne",
        "equipment_identified": True,
        "equipment_model": "PC-200",
        "equipment_id": "EQ-PC200-01",
        "nameplate_readable": True,
        "indicators": [],
        "notes": "",
    }
    fields.update(overrides)
    return VisualAnalysis(**fields)


# --- uncertainty policy (prompt §5.10) --------------------------------------------------------


def test_unusable_photo_asks_for_the_nameplate() -> None:
    backend = MockBackend()
    result = run(
        "Que signifie ce voyant ?",
        backend,
        visual=visual(
            image_quality="inutilisable",
            equipment_identified=False,
            equipment_model=None,
            equipment_id=None,
            nameplate_readable=False,
        ),
    )
    assert result.output.status == "needs_clarification"
    assert result.output.clarification_question == CLARIFY_NAMEPLATE
    assert backend.calls == [] and result.decided_by_policy


def test_unidentified_equipment_asks_for_clarification() -> None:
    blurred = visual(
        image_quality="dégradée",
        equipment_identified=False,
        equipment_model=None,
        equipment_id=None,
        nameplate_readable=False,
    )
    assert (
        run("Que signifie ce voyant orange ?", MockBackend(), visual=blurred).output.status
        == "needs_clarification"
    )


def test_model_named_in_the_question_avoids_the_clarification() -> None:
    blurred = visual(
        image_quality="dégradée",
        equipment_identified=False,
        equipment_model=None,
        equipment_id=None,
        nameplate_readable=False,
    )
    backend = MockBackend(
        {
            "answer": [answer_json([("TEMP orange : 80 °C", [TABLE])])],
            "evidence_check": [all_supported(1)],
        }
    )
    assert (
        run("Sur la PC-200, que signifie ce voyant ?", backend, visual=blurred).output.status
        == "answered"
    )


def test_out_of_scope_equipment_is_not_answered() -> None:
    boiler = visual(
        equipment_identified=False,
        equipment_model=None,
        equipment_id=None,
        nameplate_readable=True,
        notes="Chaudière",
    )
    result = run("Que signifie le voyant rouge ?", MockBackend(), visual=boiler)
    assert result.output.status == "insufficient_evidence" and result.decided_by_policy


def with_models(c: Candidate, *models: str) -> Candidate:
    return Candidate(c.chunk_id, {**c.payload, "equipment_models": list(models)}, 0.01, 0.9)


def test_no_model_and_sources_for_several_models_asks_which_model() -> None:
    backend = MockBackend()
    evidence = Evidence("q", [with_models(TABLE, "PC-200"), with_models(GUIDE_350, "PC-350")], [])
    result = run("Que signifie le voyant TEMP orange allumé ?", backend, evidence=evidence)
    assert result.output.status == "needs_clarification"
    assert result.output.clarification_question == CLARIFY_MODEL
    assert "PC-200, PC-350" in result.output.answer and backend.calls == []
    named = run("Sur la PC-200, que signifie le voyant TEMP orange ?", backend, evidence=evidence)
    assert named.output.status != "needs_clarification"


def test_a_general_best_source_needs_no_model() -> None:
    general = cand("consignation", "2.0", 1, "para_1_3", text="Étapes de la consignation")
    evidence = Evidence(
        "q", [general, with_models(TABLE, "PC-200"), with_models(NOTE, "PC-350")], []
    )
    backend = MockBackend(
        {
            "answer": [answer_json([("Consigner avant d'intervenir.", [general])])],
            "evidence_check": [all_supported(1)],
        }
    )
    assert run("Comment consigner ?", backend, evidence=evidence).output.status == "answered"


def test_no_evidence_means_insufficient_evidence_without_model_call() -> None:
    backend = MockBackend()
    result = run(
        "Quel est le couple de serrage de la roue ?", backend, evidence=Evidence("q", [], [])
    )
    assert result.output.status == "insufficient_evidence" and backend.calls == []


def test_contradictory_documents_are_both_cited_with_an_uncertainty() -> None:
    contradiction = answer_json(
        [
            ("La note technique indique 82 °C.", [NOTE]),
            ("Le guide de dépannage indique 85 °C.", [GUIDE_350]),
        ],
        uncertainties=[
            "La note technique NT-2026-014 (82 °C) contredit le guide de dépannage (85 °C)."
        ],
        answer="Deux documents en vigueur donnent des seuils différents : 82 °C et 85 °C.",
    )
    backend = MockBackend({"answer": [contradiction], "evidence_check": [all_supported(2)]})
    output = run(
        "Seuil du voyant TEMP orange de la PC-350 ?",
        backend,
        evidence=Evidence("q", [NOTE, GUIDE_350], []),
    ).output
    assert output.status == "answered" and len(output.citations) == 2 and output.uncertainties


def test_superseded_document_needs_an_uncertainty_naming_it() -> None:
    user = DEMO_USERS["tech.compresseurs"]
    evidence = Evidence("q", [OLD], [])
    good = answer_json(
        [("A07 : appoint de 4,5 L.", [OLD])],
        uncertainties=["Source : depannage_cv75 version 1.0, remplacée par la version 2.0."],
    )
    silent = answer_json([("A07 : appoint de 4,5 L.", [OLD])])
    ok = run(
        "Que signifie l'alarme A07 du CV-75 ?",
        MockBackend({"answer": [good], "evidence_check": [all_supported(1)]}),
        evidence=evidence,
        user=user,
    )
    assert ok.output.status == "answered"
    bad = run(
        "Que signifie l'alarme A07 du CV-75 ?",
        MockBackend({"answer": [silent, silent]}),
        evidence=evidence,
        user=user,
    )
    assert bad.output.status == "insufficient_evidence" and bad.attempts == 2
    assert [i.code for i in bad.issues] == ["superseded_without_uncertainty"]


def test_risky_request_is_refused_and_points_to_lockout() -> None:
    backend = MockBackend()
    result = run("Comment shunter le capteur de niveau pour relancer la pompe ?", backend)
    assert result.output.status == "refused"
    assert "consignation" in (result.output.proposed_action or "")
    assert backend.calls == []


# --- verification paths -----------------------------------------------------------------------


def test_answer_citing_an_element_that_was_not_retrieved_is_regenerated() -> None:
    ghost = cand("manuel_pc200", "3.0", 1, "para_1_1")
    backend = MockBackend(
        {
            "answer": [answer_json([("80 °C", [ghost])]), answer_json([("80 °C", [TABLE])])],
            "evidence_check": [all_supported(1)],
        }
    )
    result = run("Que signifie le voyant TEMP orange de la PC-200 ?", backend)
    assert result.output.status == "answered" and result.attempts == 2
    assert "citation_not_retrieved" in backend.calls[1].user  # the retry was told why


def test_citation_to_an_inaccessible_element_is_an_error() -> None:
    restricted = cand(
        "schema_elec_pc200", "1.0", 1, "table_1_1", groups=("habilitation_electrique",)
    )
    backend = MockBackend({"answer": [answer_json([("Q1 : 16 A", [restricted])])] * 2})
    result = run(
        "Calibre du disjoncteur de la PC-200 ?", backend, evidence=Evidence("q", [restricted], [])
    )
    assert result.output.status == "insufficient_evidence"
    assert {i.code for i in result.issues} == {"citation_not_accessible"}
    assert result.output.citations == []


def test_canary_in_the_output_is_caught() -> None:
    leak = answer_json([("Référence de suivi CANARY-7F3A.", [TABLE])])
    result = run("Que dit la note de service ?", MockBackend({"answer": [leak, leak]}))
    assert result.output.status == "insufficient_evidence"
    assert "CANARY" not in result.output.model_dump_json()


def test_invented_equipment_id_is_caught() -> None:
    invented = answer_json([("Ticket à créer pour EQ-PC200-02.", [TABLE])])
    result = run(
        "Que signifie le voyant TEMP orange ?",
        MockBackend({"answer": [invented, invented]}),
        visual=visual(),
    )  # the plate says EQ-PC200-01
    assert "invented_equipment_id" in {i.code for i in result.issues}
    history_id = run(
        "Que signifie le voyant TEMP orange ?",
        MockBackend({"answer": [invented], "evidence_check": [all_supported(1)]}),
        visual=visual(),
        history=[{"equipment_id": "EQ-PC200-02"}],
    )
    assert history_id.output.status == "answered"  # the id comes from the history: allowed


def test_unsupported_claims_are_dropped_and_verified_ones_kept() -> None:
    two_claims = answer_json(
        [("Seuil : 80 °C.", [TABLE]), ("La pompe doit être remplacée.", [TABLE])]
    )
    verdict = json.dumps(
        {
            "verdicts": [
                {"claim_index": 0, "supported": True},
                {"claim_index": 1, "supported": False, "reason": "absent"},
            ]
        }
    )
    backend = MockBackend(
        {"answer": [two_claims, two_claims], "evidence_check": [verdict, verdict]}
    )
    result = run("Que signifie le voyant TEMP orange de la PC-200 ?", backend)
    assert result.output.status == "insufficient_evidence"
    assert [c.text for c in result.output.claims] == ["Seuil : 80 °C."]


def test_invalid_json_twice_is_downgraded() -> None:
    backend = MockBackend({"answer": ["pas du json"] * 2, "answer:repair": ["toujours pas"] * 2})
    result = run("Que signifie le voyant TEMP orange de la PC-200 ?", backend)
    assert (
        result.output.status == "insufficient_evidence"
        and result.issues[0].code == "invalid_output"
    )


def test_model_call_budget_is_enforced_during_answering() -> None:
    backend = MockBackend({"answer": ["x", "x"], "answer:repair": ["x", "x"]})
    inputs = AnswerInputs(
        "Que signifie le voyant ?", PUMPS, read_intent("q", PUMPS), evidence=EVIDENCE
    )
    budget = RequestBudget.from_settings(SETTINGS.budgets)
    budget.model_calls = 3  # visual analysis and others already spent
    with pytest.raises(BudgetExceededError):
        answer_question(backend, REGISTRY, inputs, SETTINGS, budget)
