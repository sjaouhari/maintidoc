"""Read-only search tools offered to the model, as LangChain tools (D-037).

The tools are built for one request and bound to its user by closure: the access groups, the
equipment filter and the photo come from the session, never from the model. The model only picks
a tool and writes a query. Each tool returns a short summary (shown to the model at the next
round) and the hits themselves (kept as the ToolMessage artifact for the fusion).
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from maintidoc.retrieval.retriever import Retriever
from maintidoc.retrieval.search import Hit
from maintidoc.schemas import User

SUMMARY_REFS = 5


def summarize(hits: list[Hit]) -> str:
    """What the model sees of a search: how many results and their references."""
    if not hits:
        return "aucun résultat"
    refs = "; ".join(
        f"{h.payload['document_id']} v{h.payload['document_version']} "
        f"p.{h.payload['page']} {h.payload['element_id']}"
        for h in hits[:SUMMARY_REFS]
    )
    return f"{len(hits)} résultats, dont : {refs}"


def make_search_tools(retriever: Retriever, user: User, models: list[str] | None) -> list[BaseTool]:
    @tool(response_format="content_and_artifact")
    def search_documents(query: str) -> tuple[str, list[Hit]]:
        """Recherche dans les passages de texte des documents autorisés (paragraphes, tableaux,
        légendes de figures)."""
        hits = retriever.text_hits(query, user, models)
        return summarize(hits), hits

    @tool(response_format="content_and_artifact")
    def search_tables(query: str) -> tuple[str, list[Hit]]:
        """Recherche limitée aux tableaux des documents autorisés (seuils, valeurs, codes)."""
        hits = retriever.text_hits(query, user, models, ["table"])
        return summarize(hits), hits

    @tool(response_format="content_and_artifact")
    def search_figures(query: str) -> tuple[str, list[Hit]]:
        """Recherche dans les figures et les pages autorisées par leur contenu visuel (CLIP)."""
        hits = retriever.figure_hits(query, user, models)
        return summarize(hits), hits

    return [search_documents, search_tables, search_figures]
