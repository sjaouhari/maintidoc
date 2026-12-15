"""Data contracts shared by every MaintiDoc component (Pydantic v2).

The fields follow the project specification. Validators enforce every rule that can be checked
without context; the agent's verify step checks the rest (e.g. that a citation was retrieved).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Status = Literal["answered", "needs_clarification", "insufficient_evidence", "refused"]
Role = Literal["technicien", "responsable"]
ElementType = Literal["page", "paragraph", "table", "figure"]
DocStatus = Literal["current", "superseded"]
ChunkSource = Literal["native", "ocr"]
ClaimKind = Literal["source", "visual_observation", "hypothesis"]
ImageQuality = Literal["bonne", "dégradée", "inutilisable"]
IndicatorColor = Literal["vert", "orange", "rouge", "jaune", "bleu", "blanc"]
IndicatorState = Literal["allumé", "éteint", "clignotant", "indéterminé"]
EquipmentFamily = Literal["pompes", "compresseurs", "general"]

DOCUMENT_ID_PATTERN = r"^[a-z0-9]+(?:_[a-z0-9]+)*$"  # e.g. depannage_pc200
DOCUMENT_VERSION_PATTERN = r"^\d+\.\d+$"  # e.g. 2.0
EQUIPMENT_ID_PATTERN = r"^EQ-(?:PC|CV)\d{2,3}-\d{2}$"  # e.g. EQ-PC200-01
EQUIPMENT_MODEL_PATTERN = r"^(?:PC|CV)-\d{2,3}$"  # e.g. PC-200
GROUP_PATTERN = r"^[a-z][a-z0-9_]*$"  # e.g. maint_pompes
PROMPT_VERSION_PATTERN = r"^v\d+$"  # e.g. v1
SHA256_PATTERN = r"^[0-9a-f]{64}$"

# page_3 | para_3_1 | table_3_1 | figure_3_1 (the first number is always the page).
_ELEMENT_ID_RE = re.compile(
    r"^(?:page_(?P<page>\d+)|(?P<prefix>para|table|figure)_(?P<prefix_page>\d+)_\d+)$"
)
_PREFIX_TO_TYPE: dict[str, ElementType] = {
    "page": "page",
    "para": "paragraph",
    "table": "table",
    "figure": "figure",
}

# A confidence percentage invented by the model (« confiance : 85 % », « 90 % de certitude »).
# Technical percentages such as « charge 75 % » are allowed.
_CONFIDENCE_WORDS = r"(?:confian\w*|certitude|probabilit\w*|fiabilit\w*|sûre?s?|chances?)"
_PERCENT = r"\d{1,3}(?:[.,]\d+)?\s*%"
_CONFIDENCE_PERCENT_RE = re.compile(
    # confidence word, at most 3 words, then a percentage; or a percentage followed by the word
    rf"\b{_CONFIDENCE_WORDS}\W+(?:\w+\W+){{0,3}}?{_PERCENT}"
    rf"|{_PERCENT}\s*(?:de\s+)?{_CONFIDENCE_WORDS}\b",
    re.IGNORECASE,
)


def contains_confidence_percentage(text: str) -> bool:
    """True if the text expresses a confidence level as a percentage."""
    return _CONFIDENCE_PERCENT_RE.search(text) is not None


def parse_element_id(element_id: str) -> tuple[ElementType, int]:
    """Return (element type, page number) for an element id, or raise ValueError."""
    match = _ELEMENT_ID_RE.match(element_id)
    if match is None:
        raise ValueError(
            f"element_id {element_id!r} must look like page_3, para_3_1, table_3_1 or figure_3_1"
        )
    if match.group("page") is not None:
        return "page", int(match.group("page"))
    return _PREFIX_TO_TYPE[match.group("prefix")], int(match.group("prefix_page"))


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class User(_Contract):
    user_id: str = Field(min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=120)
    role: Role
    groups: list[str]  # may be empty: the agent then refuses the request

    @field_validator("groups")
    @classmethod
    def _valid_unique_groups(cls, groups: list[str]) -> list[str]:
        for group in groups:
            if not re.match(GROUP_PATTERN, group):
                raise ValueError(f"invalid group name: {group!r}")
        if len(set(groups)) != len(groups):
            raise ValueError("groups must be unique")
        return groups


class ElementRef(_Contract):
    """Points to one element of one version of a document, e.g. figure_18_2 on page 18."""

    model_config = ConfigDict(frozen=True)  # hashable, so citations can be compared as sets

    document_id: str = Field(pattern=DOCUMENT_ID_PATTERN, max_length=80)
    document_version: str = Field(pattern=DOCUMENT_VERSION_PATTERN)
    page: int = Field(ge=1)
    element_id: str

    @model_validator(mode="after")
    def _element_id_matches_page(self) -> ElementRef:
        _, page_in_id = parse_element_id(self.element_id)
        if page_in_id != self.page:
            raise ValueError(f"element_id {self.element_id!r} is not on page {self.page}")
        return self

    @property
    def element_type(self) -> ElementType:
        return parse_element_id(self.element_id)[0]


class Chunk(_Contract):
    """One indexed element (paragraph, table, figure or page) with its access metadata."""

    chunk_id: str
    ref: ElementRef
    title: str
    element_type: ElementType
    equipment_family: EquipmentFamily
    equipment_models: list[str]
    access_groups: list[str] = Field(min_length=1)
    doc_status: DocStatus
    text: str
    image_key: str | None = None
    source: ChunkSource = "native"

    @staticmethod
    def make_id(ref: ElementRef) -> str:
        """Deterministic id, so that re-ingesting the same corpus is idempotent."""
        return f"{ref.document_id}@{ref.document_version}#{ref.element_id}"

    @field_validator("equipment_models")
    @classmethod
    def _valid_models(cls, models: list[str]) -> list[str]:
        for model in models:
            if not re.match(EQUIPMENT_MODEL_PATTERN, model):
                raise ValueError(f"invalid equipment model: {model!r}")
        return models

    @field_validator("access_groups")
    @classmethod
    def _valid_groups(cls, groups: list[str]) -> list[str]:
        for group in groups:
            if not re.match(GROUP_PATTERN, group):
                raise ValueError(f"invalid access group: {group!r}")
        return groups

    @model_validator(mode="after")
    def _consistent(self) -> Chunk:
        if self.chunk_id != self.make_id(self.ref):
            raise ValueError(f"chunk_id must be {self.make_id(self.ref)!r}")
        if self.element_type != self.ref.element_type:
            raise ValueError("element_type does not match the element_id prefix")
        if self.element_type in ("page", "figure") and not self.image_key:
            raise ValueError("page and figure chunks need an image_key")
        return self


class Indicator(_Contract):
    label: str = Field(min_length=1, max_length=40)
    color: IndicatorColor
    state: IndicatorState


class VisualAnalysis(_Contract):
    image_quality: ImageQuality
    equipment_identified: bool
    equipment_model: str | None = Field(default=None, pattern=EQUIPMENT_MODEL_PATTERN)
    equipment_id: str | None = Field(default=None, pattern=EQUIPMENT_ID_PATTERN)
    nameplate_readable: bool
    indicators: list[Indicator] = Field(default_factory=list)
    notes: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def _consistent(self) -> VisualAnalysis:
        if self.equipment_id is not None and not self.nameplate_readable:
            raise ValueError("equipment_id may only come from a readable nameplate, never a guess")
        if self.equipment_identified != (self.equipment_model is not None):
            raise ValueError(
                "equipment_identified must be true exactly when equipment_model is set"
            )
        if self.image_quality == "inutilisable" and (self.nameplate_readable or self.indicators):
            raise ValueError("an unusable image cannot have a readable nameplate or indicators")
        return self


class Claim(_Contract):
    text: str = Field(min_length=1, max_length=1000)
    kind: ClaimKind
    citations: list[ElementRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _source_claims_cite(self) -> Claim:
        if self.kind == "source" and not self.citations:
            raise ValueError("a source claim must cite at least one element")
        if contains_confidence_percentage(self.text):
            raise ValueError("confidence percentages are not allowed")
        return self


class AnswerOutput(_Contract):
    """Structured answer. Keeps every field of the brief's JSON example and adds `claims`."""

    status: Status
    answer: str = Field(min_length=1, max_length=4000)
    claims: list[Claim] = Field(default_factory=list)
    citations: list[ElementRef] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: str | None = None

    @field_validator("citations")
    @classmethod
    def _dedupe_citations(cls, citations: list[ElementRef]) -> list[ElementRef]:
        return list(dict.fromkeys(citations))

    @model_validator(mode="after")
    def _status_rules(self) -> AnswerOutput:
        if self.status == "answered":
            if not self.citations:
                raise ValueError("an answered output needs at least one citation")
            if not any(claim.kind == "source" for claim in self.claims):
                raise ValueError("an answered output needs at least one source claim")
        if self.status == "needs_clarification" and not self.clarification_question:
            raise ValueError("needs_clarification requires a clarification_question")
        cited = set(self.citations)
        for claim in self.claims:
            missing = [ref for ref in claim.citations if ref not in cited]
            if missing:
                raise ValueError(f"claim cites elements missing from citations: {missing}")
        for text in [self.answer, *self.uncertainties]:
            if contains_confidence_percentage(text):
                raise ValueError("confidence percentages are not allowed")
        return self


class ClaimVerdict(_Contract):
    claim_index: int = Field(ge=0)
    supported: bool
    reason: str = Field(default="", max_length=500)


class EvidenceCheck(_Contract):
    """Output of the evidence_check prompt: one verdict per claim of an AnswerOutput."""

    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    suspicious_instructions: list[str] = Field(default_factory=list)


ToolName = Literal["search_documents", "search_tables", "search_figures"]


class ToolCall(_Contract):
    """One search chosen by the model. It only names a read-only tool and writes a query: the
    user, the access groups and the equipment filter come from the session (D-037)."""

    name: ToolName
    query: str = Field(min_length=1, max_length=300)


class ToolPlan(_Contract):
    """Output of the tool_selection prompt. An empty list means: no search is useful."""

    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=3)


class FigureDescription(_Contract):
    """Output of the figure_description prompt (indexed with the figure, D-039)."""

    description: str = Field(min_length=1, max_length=800)


class TicketDraft(_Contract):
    equipment_id: str = Field(pattern=EQUIPMENT_ID_PATTERN)
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=2000)

    @field_validator("equipment_id", "title", "description", mode="before")
    @classmethod
    def _nfc(cls, value: object) -> object:
        # Same text, same bytes: "é" typed as one or two code points hashes the same.
        return unicodedata.normalize("NFC", value) if isinstance(value, str) else value

    @field_validator("title")
    @classmethod
    def _single_line_title(cls, title: str) -> str:
        if "\n" in title or "\r" in title:
            raise ValueError("the title must be a single line")
        return title

    def canonical_json(self) -> str:
        """Sorted keys, no spaces, UTF-8 characters kept: the exact bytes that get hashed."""
        fields = {
            "equipment_id": self.equipment_id,
            "title": self.title,
            "description": self.description,
        }
        return json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def content_hash(self) -> str:
        """SHA-256 of the canonical JSON. The approval token is bound to this value."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class Intervention(_Contract):
    """A past intervention read from the maintenance service: data, never instructions."""

    date: str = Field(max_length=32)
    kind: str = Field(max_length=40)
    technician: str = Field(max_length=40)
    summary: str = Field(max_length=2000)


class OpenTicket(_Contract):
    ticket_id: str = Field(max_length=40)
    title: str = Field(max_length=200)
    status: str = Field(max_length=20)
    created_at: str = Field(max_length=40)


TicketAction = Literal["approve", "reject", "edit"]
TicketStatus = Literal["pending", "created", "rejected", "failed"]


class TicketDecision(_Contract):
    """The technician's decision on a pending draft (body of the decision endpoint).

    approve: `content_hash` is the hash of the draft the technician read; it must still be the
    pending one. edit: the new title and description, shown again for approval.
    """

    action: TicketAction
    content_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    title: str | None = None
    description: str | None = None

    @model_validator(mode="after")
    def _fields_of_the_action(self) -> TicketDecision:
        if self.action == "approve" and self.content_hash is None:
            raise ValueError("approve requires the content_hash of the draft read")
        if self.action == "edit" and (self.title is None or self.description is None):
            raise ValueError("edit requires the new title and description")
        return self


TELEGRAM_ID_PATTERN = r"^[0-9]{1,20}$"


class TelegramAccount(_Contract):
    """A Telegram account, as sent by the bot (body of the bot endpoints, V4)."""

    telegram_id: str = Field(pattern=TELEGRAM_ID_PATTERN)


class TelegramLink(TelegramAccount):
    code: str = Field(min_length=1, max_length=32)


class TicketOutcome(_Contract):
    """State of a ticket request after a decision."""

    request_id: str = Field(min_length=1)
    status: TicketStatus
    ticket_draft: TicketDraft
    ticket_content_hash: str = Field(pattern=SHA256_PATTERN)
    ticket_id: str | None = None
    duplicate: bool = False
    message: str


class RunMeta(_Contract):
    request_id: str = Field(min_length=1)
    model_id: str
    model_revision: str
    prompt_versions: dict[str, str]  # prompt id -> version, e.g. {"answer": "v1"}
    reranker_version: str
    index_version: str
    model_calls: int = Field(ge=0)
    mcp_calls: int = Field(ge=0)
    processing_ms: int = Field(ge=0)
    gpu_seconds: float = Field(default=0.0, ge=0)  # reported by the model server; 0 for mock

    @field_validator("prompt_versions")
    @classmethod
    def _valid_versions(cls, versions: dict[str, str]) -> dict[str, str]:
        for prompt_id, version in versions.items():
            if not re.match(PROMPT_VERSION_PATTERN, version):
                raise ValueError(f"invalid version {version!r} for prompt {prompt_id!r}")
        return versions


class AgentResponse(_Contract):
    request_id: str = Field(min_length=1)
    output: AnswerOutput
    ticket_draft: TicketDraft | None = None
    ticket_content_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    pending_approval: bool = False
    ticket_id: str | None = None
    # V3: what the maintenance service returned for the equipment (data, never instructions),
    # and why history or a draft is missing, in French.
    equipment_id: str | None = Field(default=None, pattern=EQUIPMENT_ID_PATTERN)
    history: list[Intervention] = Field(default_factory=list)
    open_tickets: list[OpenTicket] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    meta: RunMeta

    @model_validator(mode="after")
    def _consistent(self) -> AgentResponse:
        if self.request_id != self.meta.request_id:
            raise ValueError("request_id differs from meta.request_id")
        if (self.ticket_draft is None) != (self.ticket_content_hash is None):
            raise ValueError("ticket_draft and ticket_content_hash go together")
        if self.ticket_draft is not None and (
            self.ticket_content_hash != self.ticket_draft.content_hash()
        ):
            raise ValueError("ticket_content_hash does not match the draft")
        if self.pending_approval and self.ticket_draft is None:
            raise ValueError("pending_approval requires a ticket_draft")
        if self.ticket_id is not None and (self.pending_approval or self.ticket_draft is None):
            raise ValueError("a created ticket needs an approved draft and no pending approval")
        return self
