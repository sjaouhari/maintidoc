"""Validator tests for the data contracts in maintidoc.schemas."""

import hashlib
import json
import unicodedata
from typing import Any

import pytest
from pydantic import ValidationError

from maintidoc.schemas import (
    AgentResponse,
    AnswerOutput,
    Chunk,
    Claim,
    ElementRef,
    RunMeta,
    TicketDraft,
    User,
    VisualAnalysis,
    contains_confidence_percentage,
    parse_element_id,
)

FIG = {
    "document_id": "manuel_pc200",
    "document_version": "2.0",
    "page": 18,
    "element_id": "figure_18_2",
}
TABLE = {
    "document_id": "depannage_pc200",
    "document_version": "2.0",
    "page": 4,
    "element_id": "table_4_1",
}


def source_claim(*refs: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": "Le voyant TEMP orange signale 80 °C.",
        "kind": "source",
        "citations": list(refs),
    }


def answer(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "answered",
        "answer": "Le voyant orange TEMP indique une température de 80 °C.",
        "claims": [source_claim(TABLE)],
        "citations": [TABLE],
        "uncertainties": [],
        "clarification_question": None,
        "proposed_action": None,
    }
    base.update(overrides)
    return base


def meta(request_id: str = "req-1") -> RunMeta:
    return RunMeta(
        request_id=request_id,
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        model_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
        prompt_versions={"answer": "v1", "visual_analysis": "v1"},
        reranker_version="base",
        index_version="idx-abc123",
        model_calls=3,
        mcp_calls=2,
        processing_ms=4200,
    )


DRAFT = {
    "equipment_id": "EQ-PC200-01",
    "title": "Voyant TEMP orange",
    "description": "Contrôle requis.",
}


# --- ElementRef ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("element_id", "page", "element_type"),
    [
        ("page_3", 3, "page"),
        ("para_3_1", 3, "paragraph"),
        ("table_12_2", 12, "table"),
        ("figure_18_2", 18, "figure"),
    ],
)
def test_element_ids_are_parsed(element_id: str, page: int, element_type: str) -> None:
    assert parse_element_id(element_id) == (element_type, page)
    ref = ElementRef(
        document_id="manuel_pc200", document_version="1.0", page=page, element_id=element_id
    )
    assert ref.element_type == element_type


@pytest.mark.parametrize(
    "element_id", ["figure_18", "fig_18_2", "page_3_1", "table-4-1", "", "para_x_1"]
)
def test_malformed_element_ids_are_rejected(element_id: str) -> None:
    with pytest.raises(ValidationError):
        ElementRef(**{**FIG, "element_id": element_id})


def test_element_id_page_must_match_page_field() -> None:
    with pytest.raises(ValidationError, match="not on page"):
        ElementRef(**{**FIG, "page": 17})


@pytest.mark.parametrize(
    ("field", "value"),
    [("document_version", "v2"), ("document_id", "Manuel PC200"), ("page", 0)],
)
def test_element_ref_field_formats(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        ElementRef(**{**FIG, field: value})


def test_element_refs_are_hashable_and_comparable() -> None:
    assert ElementRef(**FIG) == ElementRef(**FIG)
    assert len({ElementRef(**FIG), ElementRef(**FIG), ElementRef(**TABLE)}) == 2


# --- User -----------------------------------------------------------------------------------


def test_user_without_groups_is_valid_but_bad_values_are_not() -> None:
    assert User(user_id="u1", display_name="Test", role="technicien", groups=[]).groups == []
    with pytest.raises(ValidationError):
        User(user_id="u1", display_name="Test", role="admin", groups=[])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        User(user_id="u1", display_name="Test", role="technicien", groups=["Maint Pompes"])
    with pytest.raises(ValidationError):
        User(user_id="u1", display_name="Test", role="technicien", groups=["a", "a"])


# --- Chunk ----------------------------------------------------------------------------------


def chunk(**overrides: Any) -> dict[str, Any]:
    ref = ElementRef(**FIG)
    base: dict[str, Any] = {
        "chunk_id": Chunk.make_id(ref),
        "ref": ref,
        "title": "Panneau de commande PC-200",
        "element_type": "figure",
        "equipment_family": "pompes",
        "equipment_models": ["PC-200"],
        "access_groups": ["maint_pompes"],
        "doc_status": "current",
        "text": "Figure 2 : panneau de commande",
        "image_key": "figures/manuel_pc200/2.0/figure_18_2.png",
        "source": "native",
    }
    base.update(overrides)
    return base


def test_valid_chunk_and_deterministic_id() -> None:
    assert Chunk(**chunk()).chunk_id == "manuel_pc200@2.0#figure_18_2"


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_id": "random-id"},
        {"element_type": "table"},
        {"image_key": None},
        {"access_groups": []},
        {"access_groups": ["Maint-Pompes"]},
        {"equipment_models": ["PC200"]},
        {"doc_status": "draft"},
        {"source": "scan"},
    ],
)
def test_invalid_chunks_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Chunk(**chunk(**overrides))


def test_paragraph_chunk_needs_no_image() -> None:
    ref = ElementRef(
        document_id="manuel_pc200", document_version="2.0", page=3, element_id="para_3_1"
    )
    c = Chunk(
        **chunk(ref=ref, chunk_id=Chunk.make_id(ref), element_type="paragraph", image_key=None)
    )
    assert c.image_key is None


# --- VisualAnalysis -------------------------------------------------------------------------


def visual(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "image_quality": "bonne",
        "equipment_identified": True,
        "equipment_model": "PC-200",
        "equipment_id": "EQ-PC200-01",
        "nameplate_readable": True,
        "indicators": [{"label": "TEMP", "color": "orange", "state": "allumé"}],
        "notes": "",
    }
    base.update(overrides)
    return base


def test_valid_visual_analysis() -> None:
    assert VisualAnalysis(**visual()).indicators[0].color == "orange"


@pytest.mark.parametrize(
    "overrides",
    [
        {"nameplate_readable": False},  # equipment_id without a readable nameplate = a guess
        {"equipment_identified": False},  # model set but not identified
        {"equipment_model": None, "equipment_id": None},  # identified without a model
        {"image_quality": "inutilisable"},  # unusable image with readable plate + indicators
        {"indicators": [{"label": "TEMP", "color": "ambre", "state": "allumé"}]},
        {"indicators": [{"label": "TEMP", "color": "orange", "state": "on"}]},
        {"equipment_id": "PC200-01"},
        {"confidence": 0.9},  # extra fields are forbidden
    ],
)
def test_invalid_visual_analysis_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        VisualAnalysis(**visual(**overrides))


def test_unusable_image_without_details_is_valid() -> None:
    va = VisualAnalysis(
        image_quality="inutilisable",
        equipment_identified=False,
        nameplate_readable=False,
        notes="Photo floue.",
    )
    assert va.equipment_id is None and va.indicators == []


# --- Claim / AnswerOutput -------------------------------------------------------------------


def test_brief_example_output_is_valid() -> None:
    """The brief's §7 example, plus document_version (DECISIONS D-010)."""
    example = {
        "status": "needs_clarification",
        "answer": "Le modèle de l’équipement doit être confirmé.",
        "citations": [
            {
                "document_id": "manuel_pompe_a",
                "document_version": "1.0",
                "page": 18,
                "element_id": "figure_18_2",
            }
        ],
        "uncertainties": ["La plaque signalétique est illisible."],
        "clarification_question": "Pouvez-vous photographier la plaque signalétique ?",
        "proposed_action": None,
    }
    out = AnswerOutput.model_validate_json(json.dumps(example))
    assert out.claims == [] and out.status == "needs_clarification"


def test_source_claim_must_cite_but_hypothesis_need_not() -> None:
    with pytest.raises(ValidationError, match="source claim"):
        Claim(text="Seuil 80 °C.", kind="source", citations=[])
    assert Claim(text="Peut-être un capteur encrassé.", kind="hypothesis").citations == []


def test_valid_answer() -> None:
    assert AnswerOutput(**answer()).status == "answered"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"citations": [], "claims": []}, "at least one citation"),
        (
            {"claims": [{"text": "Hypothèse.", "kind": "hypothesis", "citations": []}]},
            "source claim",
        ),
        (
            {"status": "needs_clarification", "clarification_question": None},
            "clarification_question",
        ),
        (
            {"status": "needs_clarification", "clarification_question": "   "},
            "clarification_question",
        ),
        ({"claims": [source_claim(FIG)]}, "missing from citations"),
        ({"answer": "Confiance : 85 %."}, "confidence"),
        ({"uncertainties": ["Je suis sûr à 90 % du diagnostic."]}, "confidence"),
        ({"status": "ok"}, "status"),
        ({"extra": "field"}, "extra"),
    ],
)
def test_invalid_answers_are_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        AnswerOutput(**answer(**overrides))


@pytest.mark.parametrize("status", ["insufficient_evidence", "refused"])
def test_abstentions_need_no_citation(status: str) -> None:
    out = AnswerOutput(**answer(status=status, claims=[], citations=[]))
    assert out.citations == []


def test_duplicate_citations_are_removed() -> None:
    out = AnswerOutput(**answer(citations=[TABLE, TABLE, FIG]))
    assert [c.element_id for c in out.citations] == ["table_4_1", "figure_18_2"]


@pytest.mark.parametrize(
    "text",
    [
        "Confiance : 85 %",
        "je suis sûr à 90 % que",
        "avec 90 % de certitude",
        "probabilité de panne de 70 %",
        "niveau de confiance estimé à 95,5 %",
        "80 % de chances",
    ],
)
def test_confidence_percentages_are_detected(text: str) -> None:
    assert contains_confidence_percentage(text)


@pytest.mark.parametrize(
    "text",
    [
        "Taux de charge 75 %",
        "Humidité relative maximale : 80 %",
        "Ouvrir la vanne à 100 %.",
        "Assurez-vous que la charge reste sous 90 %.",
        "Confiance dans la procédure de consignation.",
    ],
)
def test_technical_percentages_are_allowed(text: str) -> None:
    assert not contains_confidence_percentage(text)


# --- TicketDraft ----------------------------------------------------------------------------


def test_content_hash_is_sha256_of_canonical_json() -> None:
    draft = TicketDraft(**DRAFT)
    expected_json = json.dumps(DRAFT, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert draft.canonical_json() == expected_json
    assert draft.content_hash() == hashlib.sha256(expected_json.encode("utf-8")).hexdigest()
    assert draft.content_hash() == TicketDraft(**DRAFT).content_hash()


@pytest.mark.parametrize("field", ["equipment_id", "title", "description"])
def test_any_change_changes_the_hash(field: str) -> None:
    changed = {**DRAFT, field: "EQ-PC200-02" if field == "equipment_id" else DRAFT[field] + "!"}
    assert TicketDraft(**changed).content_hash() != TicketDraft(**DRAFT).content_hash()


def test_equivalent_unicode_and_outer_whitespace_hash_the_same() -> None:
    decomposed = unicodedata.normalize("NFD", "Pression élevée")
    a = TicketDraft(**{**DRAFT, "title": "Pression élevée"})
    b = TicketDraft(**{**DRAFT, "title": f"  {decomposed}  "})
    assert a.content_hash() == b.content_hash()


@pytest.mark.parametrize(
    "overrides",
    [
        {"title": "x" * 121},
        {"description": "x" * 2001},
        {"title": ""},
        {"title": "Ligne 1\nLigne 2"},
        {"equipment_id": "EQ-XX200-01"},
        {"equipment_id": "eq-pc200-01"},
    ],
)
def test_invalid_ticket_drafts_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TicketDraft(**{**DRAFT, **overrides})


def test_ticket_limits_are_inclusive() -> None:
    TicketDraft(**{**DRAFT, "title": "x" * 120, "description": "y" * 2000})


# --- RunMeta / AgentResponse ----------------------------------------------------------------


def test_run_meta_rejects_negative_counts_and_bad_versions() -> None:
    with pytest.raises(ValidationError):
        RunMeta(**{**meta().model_dump(), "model_calls": -1})
    with pytest.raises(ValidationError):
        RunMeta(**{**meta().model_dump(), "prompt_versions": {"answer": "1"}})


def test_agent_response_with_pending_ticket() -> None:
    draft = TicketDraft(**DRAFT)
    resp = AgentResponse(
        request_id="req-1",
        output=AnswerOutput(**answer()),
        ticket_draft=draft,
        ticket_content_hash=draft.content_hash(),
        pending_approval=True,
        meta=meta(),
    )
    assert resp.ticket_id is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"ticket_content_hash": "0" * 64},  # hash of other content
        {"ticket_content_hash": None},  # draft without hash
        {"ticket_draft": None},  # hash without draft
        {"ticket_id": "T-1"},  # created while still pending
        {"meta": "other"},  # request id mismatch
    ],
)
def test_inconsistent_agent_responses_are_rejected(overrides: dict[str, Any]) -> None:
    draft = TicketDraft(**DRAFT)
    fields: dict[str, Any] = {
        "request_id": "req-1",
        "output": AnswerOutput(**answer()),
        "ticket_draft": draft,
        "ticket_content_hash": draft.content_hash(),
        "pending_approval": True,
        "meta": meta(),
    }
    if overrides.get("meta") == "other":
        overrides = {"meta": meta("req-2")}
    fields.update(overrides)
    with pytest.raises(ValidationError):
        AgentResponse(**fields)


def test_pending_approval_requires_a_draft() -> None:
    with pytest.raises(ValidationError):
        AgentResponse(
            request_id="req-1", output=AnswerOutput(**answer()), pending_approval=True, meta=meta()
        )
