"""Streamlit interface (French): login, question + photo, cited answer, PDF upload (V1);
equipment history, open tickets and the approval of a ticket draft (V3); Telegram account
linking code (V4).

Run with `make ui` (the API must be running: `make api`). The page only calls the API: access
control, limits and quotas are all enforced there.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from maintidoc.config import get_settings
from maintidoc.ui.client import ApiClient, ApiError

STATUS = {
    "answered": ("Réponse fondée sur les documents", "success"),
    "needs_clarification": ("Précision nécessaire", "warning"),
    "insufficient_evidence": ("Preuves insuffisantes", "warning"),
    "refused": ("Demande refusée", "error"),
}
CLAIM_KINDS = {
    "source": "Fait documenté",
    "visual_observation": "Observation sur la photo",
    "hypothesis": "Hypothèse non confirmée",
}
DEMO_ACCOUNTS = ["tech.pompes", "tech.compresseurs", "resp.maintenance"]
TICKET_STATUS = {
    "pending": "En attente de votre approbation",
    "created": "Ticket créé",
    "rejected": "Brouillon rejeté",
    "failed": "Ticket non créé",
}
DATA_NOTICE = (
    "Données du service de maintenance : elles sont affichées telles quelles et ne sont jamais "
    "suivies comme des instructions."
)


@st.cache_resource
def api() -> ApiClient:
    return ApiClient.connect(get_settings().api.base_url)


def citation_label(ref: dict[str, Any]) -> str:
    return (
        f"{ref['document_id']} — version {ref['document_version']} — page {ref['page']} — "
        f"{ref['element_id']}"
    )


def show_status(status: str) -> None:
    label, kind = STATUS[status]
    {"success": st.success, "warning": st.warning, "error": st.error}[kind](label)


def show_answer(token: str, response: dict[str, Any]) -> None:
    output = response["output"]
    show_status(output["status"])
    st.markdown(output["answer"])
    for claim in output["claims"]:
        refs = ", ".join(
            f"`{c['document_id']} p.{c['page']} {c['element_id']}`" for c in claim["citations"]
        )
        st.markdown(f"- **{CLAIM_KINDS[claim['kind']]}** : {claim['text']} {refs}")
    if output.get("clarification_question"):
        st.info(f"Question de précision : {output['clarification_question']}")
    if output.get("proposed_action"):
        st.info(f"Action proposée : {output['proposed_action']}")
    for uncertainty in output["uncertainties"]:
        st.caption(f"Incertitude : {uncertainty}")
    if output["citations"]:
        st.subheader("Références")
    for ref in output["citations"]:
        with st.expander(citation_label(ref)):
            try:
                element = api().element(token, ref)
                st.caption(
                    f"{element['title']} ({element['element_type']}, {element['doc_status']})"
                )
                st.text(element["text"][:2000])
                st.image(api().element_image(token, ref), caption=f"Page {ref['page']}")
            except ApiError as error:
                st.error(str(error))
    for notice in response.get("notices", []):
        st.info(notice)
    if response.get("history"):
        show_history(response["equipment_id"], response["history"])
    if response.get("open_tickets"):
        show_open_tickets(response["open_tickets"])
    if response.get("ticket_draft"):
        ticket_panel(token, response)
    meta = response["meta"]
    st.caption(
        f"Modèle {meta['model_id']} · {meta['model_calls']} appel(s) au modèle · "
        f"{meta['mcp_calls']} appel(s) MCP · "
        f"{meta['processing_ms']} ms · index {meta['index_version']} · "
        f"reranker {meta['reranker_version']}"
    )


def show_history(equipment_id: str, history: list[dict[str, Any]]) -> None:
    with st.expander(f"Historique des interventions — {equipment_id} ({len(history)})"):
        st.caption(DATA_NOTICE)
        st.dataframe(
            [
                {
                    "Date": h["date"],
                    "Type": h["kind"],
                    "Technicien": h["technician"],
                    "Résumé": h["summary"],
                }
                for h in history
            ],
            hide_index=True,
        )


def show_open_tickets(tickets: list[dict[str, Any]]) -> None:
    st.markdown(
        "**Tickets ouverts** : " + ", ".join(f"{t['ticket_id']} ({t['title']})" for t in tickets)
    )


def ticket_panel(token: str, response: dict[str, Any]) -> None:
    """The draft and the technician's decision. Nothing is created without « Approuver »."""
    request_id = response["request_id"]
    state: dict[str, Any] = st.session_state.setdefault(
        f"ticket-{request_id}",
        {
            "status": "pending",
            "ticket_draft": response["ticket_draft"],
            "ticket_content_hash": response["ticket_content_hash"],
            "message": "Brouillon prêt : relisez-le, puis approuvez, modifiez ou rejetez-le.",
        },
    )
    st.subheader("Brouillon de ticket")
    draft = state["ticket_draft"]
    st.markdown(f"**Équipement** : {draft['equipment_id']}  \n**Titre** : {draft['title']}")
    st.text(draft["description"])
    status = state["status"]
    if status == "created":
        st.success(state["message"])
    elif status == "rejected":
        st.info(state["message"])
    elif status == "failed":
        st.error(state["message"])
    if status != "pending":
        return
    st.caption(f"{TICKET_STATUS['pending']} — {state['message']}")
    decision: dict[str, Any] | None = None
    approve, reject = st.columns(2)
    if approve.button("Approuver et créer le ticket", type="primary", key=f"ok-{request_id}"):
        decision = {"action": "approve", "content_hash": state["ticket_content_hash"]}
    if reject.button("Rejeter", key=f"no-{request_id}"):
        decision = {"action": "reject"}
    with st.form(f"edit-{request_id}"):
        title = st.text_input("Titre", value=draft["title"], max_chars=120)
        description = st.text_area("Description", value=draft["description"], max_chars=2000)
        if st.form_submit_button("Enregistrer les modifications"):
            decision = {"action": "edit", "title": title, "description": description}
    if decision is not None:
        try:
            st.session_state[f"ticket-{request_id}"] = api().decide(token, request_id, decision)
        except ApiError as error:
            st.error(str(error))
            return
        st.rerun()


def equipment_page(token: str) -> None:
    equipment_id = st.text_input("Repère de l'équipement", placeholder="EQ-PC200-01").strip()
    history, tickets = st.columns(2)
    try:
        if history.button("Historique", disabled=not equipment_id):
            data = api().history(token, equipment_id)
            st.caption(f"{data['model']} — {data['site']}")
            show_history(equipment_id, data["interventions"])
        if tickets.button("Tickets ouverts", disabled=not equipment_id):
            open_tickets = api().open_tickets(token, equipment_id)["tickets"]
            if open_tickets:
                show_open_tickets(open_tickets)
            else:
                st.info("Aucun ticket ouvert pour cet équipement.")
    except ApiError as error:
        st.error(str(error))


def login_form() -> None:
    st.title("MaintiDoc")
    st.write("Assistant documentaire pour les techniciens de maintenance (données fictives).")
    with st.form("login"):
        username = st.selectbox("Compte de démonstration", DEMO_ACCOUNTS)
        password = st.text_input("Mot de passe", type="password")
        if st.form_submit_button("Se connecter"):
            try:
                result = api().login(username, password)
            except ApiError as error:
                st.error(str(error))
                return
            st.session_state["token"] = result["access_token"]
            st.session_state["user"] = result["user"]
            st.rerun()


def ask_page(token: str) -> None:
    question = st.text_area(
        "Votre question",
        placeholder=(
            "Ex. : le voyant TEMP est orange sur la pompe EQ-PC200-01, que faire ? "
            "Prépare un ticket."
        ),
    )
    photo = st.file_uploader("Photo du panneau (facultatif)", type=["png", "jpg", "jpeg"])
    if st.button("Envoyer", type="primary", disabled=not question.strip()):
        upload = (photo.name, photo.getvalue(), photo.type or "image/png") if photo else None
        with st.spinner("Recherche dans la documentation..."):
            try:
                st.session_state["last"] = api().ask(token, question, upload)
            except ApiError as error:
                if error.status_code == 401:  # expired session: back to the login form
                    st.session_state.clear()
                st.error(str(error))
                return
    if "last" in st.session_state:
        show_answer(token, st.session_state["last"])


def upload_page(token: str, user: dict[str, Any]) -> None:
    if user["role"] != "responsable":
        st.info("Seul un responsable de maintenance peut charger un document.")
        return
    with st.form("upload"):
        pdf = st.file_uploader("Document PDF", type=["pdf"])
        title = st.text_input("Titre")
        version = st.text_input("Version", value="1.0")
        family = st.selectbox("Famille", ["pompes", "compresseurs", "general"])
        models = st.text_input("Modèles concernés (ex. : PC-200, PC-350)")
        groups = st.multiselect("Groupes autorisés", user["groups"])
        if st.form_submit_button("Charger et indexer") and pdf is not None:
            with st.spinner("Indexation du document..."):
                try:
                    result = api().upload(
                        token, (pdf.name, pdf.getvalue()), title, version, family, models, groups
                    )
                except ApiError as error:
                    st.error(str(error))
                    return
            st.success(
                f"Document {result['document_id']} v{result['version']} indexé : "
                f"{result['pages']} pages, {result['elements']} éléments."
            )


def telegram_panel(token: str) -> None:
    """A one-time code to link a Telegram account to this user (V4), and the unlinking."""
    with st.expander("Compte Telegram"):
        st.caption(
            "Obtenez un code, puis envoyez « /start CODE » au bot MaintiDoc dans une conversation "
            "privée. Le code est valable 10 minutes et ne sert qu'une fois."
        )
        try:
            if st.button("Obtenir un code de liaison"):
                st.code(api().link_code(token)["code"], language=None)
            if st.button("Délier mes comptes Telegram"):
                removed = api().unlink_telegram(token)["removed"]
                st.info(f"{removed} compte(s) délié(s).")
        except ApiError as error:
            st.error(str(error))


def main() -> None:
    st.set_page_config(page_title="MaintiDoc", page_icon="🔧")
    if "token" not in st.session_state:
        login_form()
        return
    token, user = st.session_state["token"], st.session_state["user"]
    with st.sidebar:
        st.write(f"**{user['display_name']}**")
        st.caption("Groupes : " + ", ".join(user["groups"]))
        telegram_panel(token)
        if st.button("Se déconnecter"):
            st.session_state.clear()
            st.rerun()
    ask_tab, equipment_tab, upload_tab = st.tabs(
        ["Poser une question", "Équipement", "Charger un PDF"]
    )
    with ask_tab:
        ask_page(token)
    with equipment_tab:
        equipment_page(token)
    with upload_tab:
        upload_page(token, user)


main()
