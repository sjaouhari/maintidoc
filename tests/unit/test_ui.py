"""The Streamlit interface: its API client end to end, and the login page rendering."""

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from tests.conftest import plug_maintenance

from maintidoc.api.app import Services, create_app
from maintidoc.config import REPO_ROOT
from maintidoc.corpus.catalog import Catalog
from maintidoc.ui.client import ApiClient, ApiError
from maintidoc.vlm.images import PNG_MAGIC


def test_client_login_ask_and_show_references(api_services: Services) -> None:
    api = ApiClient(TestClient(create_app(api_services)))
    token = api.login("tech.pompes", api_services.demo_password)["access_token"]
    response = api.ask(token, "Le voyant TEMP orange est allumé sur la pompe PC-200, que faire ?")
    ref = response["output"]["citations"][0]
    assert api.element(token, ref)["text"]
    assert api.element_image(token, ref).startswith(PNG_MAGIC)


def test_client_reports_api_errors_in_french(api_services: Services) -> None:
    api = ApiClient(TestClient(create_app(api_services)))
    with pytest.raises(ApiError, match="mot de passe incorrect") as error:
        api.login("tech.pompes", "mauvais")
    assert error.value.status_code == 401
    token = api.login("tech.pompes", api_services.demo_password)["access_token"]
    with pytest.raises(ApiError, match="responsable"):
        api.upload(token, ("a.pdf", b"%PDF-1.7"), "Titre", "1.0", "pompes", "", ["maint_pompes"])


def test_client_history_draft_edit_and_approval(api_services: Services, catalog: Catalog) -> None:
    plug_maintenance(api_services, catalog)
    api = ApiClient(TestClient(create_app(api_services)))
    token = api.login("tech.pompes", api_services.demo_password)["access_token"]
    assert len(api.history(token, "EQ-PC200-01")["interventions"]) == 4
    assert api.open_tickets(token, "EQ-PC200-01")["tickets"][0]["ticket_id"] == "TK-2026-0001"
    response = api.ask(token, "Voyant TEMP orange sur EQ-PC200-01 : fais un ticket.")
    request_id = response["request_id"]
    assert api.pending_ticket(token, request_id)["status"] == "pending"
    edited = api.decide(
        token,
        request_id,
        {"action": "edit", "title": "EQ-PC200-01 : surchauffe", "description": "Voyant TEMP."},
    )
    created = api.decide(
        token, request_id, {"action": "approve", "content_hash": edited["ticket_content_hash"]}
    )
    assert created["status"] == "created" and created["ticket_id"].startswith("TK-")
    with pytest.raises(ApiError, match="Aucun brouillon") as error:
        api.pending_ticket(token, request_id)
    assert error.value.status_code == 404


def test_login_page_renders_in_french() -> None:
    app = AppTest.from_file(str(REPO_ROOT / "src" / "maintidoc" / "ui" / "app.py"))
    app.run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "MaintiDoc"
    assert app.button[0].label == "Se connecter"
