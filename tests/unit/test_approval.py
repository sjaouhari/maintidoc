"""Approval tokens: bound to the user and the exact content, signed, expiring, unique nonce."""

import pytest

from maintidoc.schemas import TicketDraft
from maintidoc.security.approval import (
    InvalidApprovalError,
    create_approval_token,
    verify_approval_token,
)

SECRET = "approval-secret-for-tests-only-0123456789"
NOW = 1_800_000_000.0
DRAFT = TicketDraft(
    equipment_id="EQ-PC200-01",
    title="EQ-PC200-01 : voyant TEMP orange",
    description="Constat : voyant TEMP orange allumé.",
)


def token(user_id: str = "tech.pompes", content_hash: str | None = None) -> str:
    return create_approval_token(
        user_id, content_hash or DRAFT.content_hash(), "a" * 32, SECRET, 600, now=NOW
    )


def test_a_valid_token_returns_its_payload() -> None:
    payload = verify_approval_token(token(), SECRET, "tech.pompes", DRAFT.content_hash(), now=NOW)
    assert payload.user_id == "tech.pompes"
    assert payload.request_id == "a" * 32
    assert payload.exp == int(NOW) + 600
    assert len(payload.nonce) == 32


def test_each_approval_gets_a_new_nonce() -> None:
    first = verify_approval_token(token(), SECRET, "tech.pompes", DRAFT.content_hash(), now=NOW)
    second = verify_approval_token(token(), SECRET, "tech.pompes", DRAFT.content_hash(), now=NOW)
    assert first.nonce != second.nonce


@pytest.mark.parametrize(
    ("user_id", "content_hash", "secret", "now", "reason"),
    [
        ("resp.maintenance", None, SECRET, NOW, "autre utilisateur"),
        ("tech.pompes", "0" * 64, SECRET, NOW, "diffère"),
        ("tech.pompes", None, "another-secret-0123456789abcdef", NOW, "signature"),
        ("tech.pompes", None, SECRET, NOW + 601, "expiré"),
    ],
)
def test_a_token_for_another_user_content_secret_or_time_is_refused(
    user_id: str, content_hash: str | None, secret: str, now: float, reason: str
) -> None:
    with pytest.raises(InvalidApprovalError, match=reason):
        verify_approval_token(token(), secret, user_id, content_hash or DRAFT.content_hash(), now)


def test_an_edited_draft_no_longer_matches_the_token() -> None:
    edited = DRAFT.model_copy(update={"title": "EQ-PC200-01 : voyant TEMP rouge"})
    with pytest.raises(InvalidApprovalError, match="diffère"):
        verify_approval_token(token(), SECRET, "tech.pompes", edited.content_hash(), now=NOW)


@pytest.mark.parametrize("bad", ["", "abc", "a.b.c", "!!!.???", token().split(".")[0] + ".AAAA"])
def test_malformed_or_forged_tokens_are_refused(bad: str) -> None:
    with pytest.raises(InvalidApprovalError):
        verify_approval_token(bad, SECRET, "tech.pompes", DRAFT.content_hash(), now=NOW)


def test_a_tampered_payload_breaks_the_signature() -> None:
    payload, signature = token().split(".")
    forged = create_approval_token(
        "tech.pompes", DRAFT.content_hash(), "a" * 32, "other-secret", 600, now=NOW
    ).split(".")[0]
    with pytest.raises(InvalidApprovalError, match="signature"):
        verify_approval_token(
            f"{forged}.{signature}", SECRET, "tech.pompes", DRAFT.content_hash(), now=NOW
        )
    assert payload != forged
