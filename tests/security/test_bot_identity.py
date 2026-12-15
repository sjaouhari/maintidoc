"""V4 identities (L4.2, hard rules 2, 3 and 7): only the bot, with its key, can turn a Telegram
account into a user token, and only for an account its user linked with a one-time code."""

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from tests.conftest import plug_maintenance

from maintidoc.api.app import LINK_ATTEMPTS_PER_HOUR, Services, create_app
from maintidoc.auth.identities import (
    CODE_ALPHABET,
    CODE_LENGTH,
    CODE_TTL_S,
    Identities,
    MemoryIdentityStore,
)
from maintidoc.corpus.catalog import Catalog

Login = Callable[[TestClient, str], dict[str, str]]
BOT_KEY = "cle-du-bot-pour-les-tests-0123456789"
BOT = {"X-Bot-Key": BOT_KEY}
TELEGRAM_ID = "424242424242"


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def clock() -> Clock:
    return Clock()


@pytest.fixture()
def store() -> MemoryIdentityStore:
    return MemoryIdentityStore()


@pytest.fixture()
def client(
    api_services: Services, catalog: Catalog, store: MemoryIdentityStore, clock: Clock
) -> TestClient:
    plug_maintenance(api_services, catalog)
    api_services.identities = Identities(store, api_services.user_hash_salt, clock)
    api_services.bot_api_key = BOT_KEY
    return TestClient(create_app(api_services))


def new_code(client: TestClient, login_as: Login, username: str = "tech.pompes") -> str:
    response = client.post("/v1/link-codes", headers=login_as(client, username))
    assert response.status_code == 200, response.text
    code: str = response.json()["code"]
    return code


def link(client: TestClient, code: str, telegram_id: str = TELEGRAM_ID) -> int:
    body = {"telegram_id": telegram_id, "code": code}
    return client.post("/v1/bot/link", json=body, headers=BOT).status_code


def bot_token(client: TestClient, telegram_id: str = TELEGRAM_ID) -> str | None:
    response = client.post("/v1/bot/token", json={"telegram_id": telegram_id}, headers=BOT)
    if response.status_code != 200:
        return None
    token: str = response.json()["access_token"]
    return token


@pytest.mark.parametrize("headers", [{}, {"X-Bot-Key": "mauvaise-cle"}])
def test_bot_endpoints_need_the_bot_key(client: TestClient, headers: dict[str, str]) -> None:
    body = {"telegram_id": TELEGRAM_ID}
    assert client.post("/v1/bot/token", json=body, headers=headers).status_code == 401
    body_link = {**body, "code": "ABCDEFGH"}
    assert client.post("/v1/bot/link", json=body_link, headers=headers).status_code == 401


def test_without_a_configured_key_the_bot_endpoints_are_off(
    api_services: Services, store: MemoryIdentityStore
) -> None:
    api_services.identities = Identities(store, api_services.user_hash_salt)
    api_services.bot_api_key = None
    client = TestClient(create_app(api_services))
    response = client.post("/v1/bot/token", json={"telegram_id": TELEGRAM_ID}, headers=BOT)
    assert response.status_code == 503


def test_a_link_code_needs_a_session(client: TestClient) -> None:
    assert client.post("/v1/link-codes").status_code == 401


def test_codes_are_random_short_and_typeable(client: TestClient, login_as: Login) -> None:
    codes = {new_code(client, login_as) for _ in range(5)}
    assert len(codes) == 5
    assert all(len(c) == CODE_LENGTH and set(c) <= set(CODE_ALPHABET) for c in codes)


def test_an_unlinked_account_gets_no_token(client: TestClient) -> None:
    assert bot_token(client) is None


def test_a_code_links_once(client: TestClient, login_as: Login) -> None:
    code = new_code(client, login_as)
    assert link(client, code.lower()) == 200  # typed in lower case: still the same code
    assert bot_token(client) is not None
    assert link(client, code, "777") == 400  # used: a second account cannot reuse it
    assert bot_token(client, "777") is None


def test_a_new_code_replaces_the_previous_one(client: TestClient, login_as: Login) -> None:
    first = new_code(client, login_as)
    new_code(client, login_as)
    assert link(client, first) == 400


def test_an_expired_code_is_refused(client: TestClient, login_as: Login, clock: Clock) -> None:
    code = new_code(client, login_as)
    clock.now += CODE_TTL_S + 1
    assert link(client, code) == 400
    assert bot_token(client) is None


def test_guessing_codes_is_limited(client: TestClient) -> None:
    for _ in range(LINK_ATTEMPTS_PER_HOUR):
        assert link(client, "ZZZZZZZZ") == 400
    assert link(client, "ZZZZZZZZ") == 429


def test_the_raw_telegram_id_is_never_stored(
    client: TestClient, login_as: Login, store: MemoryIdentityStore
) -> None:
    link(client, new_code(client, login_as))
    assert store.links and all(TELEGRAM_ID not in key for keys in store.links for key in keys)


def test_the_bot_token_carries_only_the_linked_users_rights(
    client: TestClient, login_as: Login
) -> None:
    link(client, new_code(client, login_as, "tech.pompes"))
    headers = {"Authorization": f"Bearer {bot_token(client)}"}
    assert client.get("/v1/me", headers=headers).json()["user_id"] == "tech.pompes"
    own = client.get("/v1/equipment/EQ-PC200-01/history", headers=headers)
    other = client.get("/v1/equipment/EQ-CV55-01/history", headers=headers)
    assert own.status_code == 200 and other.status_code == 404
    upload = client.post(
        "/v1/documents",
        headers=headers,
        data={"title": "Manuel", "family": "pompes", "access_groups": ["maint_pompes"]},
        files={"file": ("manuel.pdf", b"%PDF-1.7", "application/pdf")},
    )
    assert upload.status_code == 403  # a responsible's right, never a technician's


def test_unlinking_revokes_the_bot_access(client: TestClient, login_as: Login) -> None:
    link(client, new_code(client, login_as))
    assert bot_token(client) is not None
    removed = client.delete("/v1/links/telegram", headers=login_as(client, "tech.pompes"))
    assert removed.json() == {"removed": 1}
    assert bot_token(client) is None
