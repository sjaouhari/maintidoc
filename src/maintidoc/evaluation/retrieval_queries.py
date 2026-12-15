"""Retrieval queries generated from the manifest, per split, with graded relevance.

Each split has its own question templates: the wording used to evaluate (val, test) is never
the wording used to train the reranker (train). Unanswerable queries (no access, out of scope)
are added to calibrate the abstention threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from maintidoc.auth.users import FAMILY_USERS
from maintidoc.corpus.catalog import MODEL_SPLITS

GRAMMAR = {
    "pompes": {"sur": "sur la", "Sur": "Sur la", "de": "de la", "ma": "ma"},
    "compresseurs": {"sur": "sur le", "Sur": "Sur le", "de": "du", "ma": "mon"},
}
STATE = {"allumé": "allumé en continu", "clignotant": "clignotant"}

TEMPLATES: dict[str, dict[str, str]] = {
    "alarm": {
        "train": "Que signifie le voyant {indicator} {color} {state} {sur} {model} ?",
        "val": "{Sur} {model}, le voyant {color} {indicator} est {state} : "
        "qu'est-ce que cela indique ?",
        "test": "Le panneau de {ma} {model} affiche {indicator} {color} {state}, "
        "que dois-je comprendre ?",
    },
    "procedure_interval": {
        "train": "À quel intervalle faut-il réaliser « {title} » {sur} {model} ?",
        "val": "Tous les combien d'heures faut-il faire « {title} » {sur} {model} ?",
        "test": "Quelle est la périodicité de l'opération « {title} » {sur} {model} ?",
    },
    "procedure_param": {
        "train": "{label} pour « {title} » {sur} {model} ?",
        "val": "Pour « {title} » {sur} {model}, quelle est la valeur de « {label} » ?",
        "test": "Je réalise « {title} » {sur} {model} : quel est le paramètre « {label} » ?",
    },
    "spec": {
        "train": "Quelle est la valeur « {label} » {de} {model} ?",
        "val": "{label} {de} {model} ?",
        "test": "Peux-tu me donner « {label} » {de} {model} ?",
    },
    "electrical": {
        "train": "Dans le schéma électrique {de} {model}, que vaut « {label} » ?",
        "val": "Schéma électrique {de} {model} : quelle est la valeur de « {label} » ?",
        "test": "Pour l'armoire électrique {de} {model}, donne-moi « {label} ».",
    },
    "panel": {
        "train": "Montre-moi le panneau de commande {de} {model}.",
        "val": "À quoi ressemble le panneau de commande {de} {model} ?",
        "test": "Je cherche le repérage des voyants du panneau {de} {model}.",
    },
}

# Questions that must not be answered: out of scope, or about documents the user cannot see.
UNANSWERABLE: dict[str, list[tuple[str, str]]] = {
    "train": [
        ("tech.pompes", "Comment purger le circuit de chauffage de la chaudière CH-40 ?"),
        ("tech.compresseurs", "Quel est le diamètre de la roue de la PC-200 ?"),
        ("tech.pompes", "Quel est le réglage du relais thermique F2 de la PC-350 ?"),
        ("tech.compresseurs", "Quelle est la vitesse maximale du chariot élévateur ?"),
    ],
    "val": [
        ("tech.pompes", "Que signifie le voyant SURCHAUFFE rouge sur la chaudière CH-40 ?"),
        ("tech.compresseurs", "Que signifie le voyant NIVEAU bleu allumé sur la PC-500 ?"),
        ("tech.pompes", "Quel est le calibre du disjoncteur Q1 de la PC-500 ?"),
        ("tech.pompes", "Quelle est la pression de gonflage des pneus du chariot élévateur ?"),
        ("tech.compresseurs", "Comment remplacer la garniture mécanique de la PC-500 ?"),
        ("tech.pompes", "Quel est l'intervalle de vidange de l'huile du CV-110 ?"),
        ("tech.compresseurs", "Quelle est la section des câbles du CV-110 ?"),
        ("tech.pompes", "Quelle est la recette de la pâte à crêpes ?"),
    ],
    "test": [
        ("tech.pompes", "Le brûleur de la chaudière CH-40 ne démarre plus, que faire ?"),
        ("tech.compresseurs", "Quel est le seuil d'alarme de température de la PC-750 ?"),
        ("tech.compresseurs", "Quel est le calibre du disjoncteur général du CV-160 ?"),
        ("tech.pompes", "Quel est le volume d'huile du CV-160 ?"),
    ],
}


@dataclass(frozen=True)
class RetrievalQuery:
    query_id: str
    split: str
    kind: str
    question: str
    user_id: str
    model: str | None
    gold: tuple[str, ...] = ()
    relevance: dict[str, int] = field(default_factory=dict)

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def chunk_id(document_id: str, version: str, element_id: str) -> str:
    return f"{document_id}@{version}#{element_id}"


def _page_of(element_id: str) -> int:
    return int(element_id.split("_")[1])


def _relevance(
    locations: list[dict[str, Any]], elements_by_doc: dict[tuple[str, str], list[str]]
) -> dict[str, int]:
    """Gold elements count 2; any other element of the same page (and the page itself) counts 1."""
    relevance: dict[str, int] = {}
    for loc in locations:
        key = (loc["document_id"], loc["document_version"])
        for element_id in elements_by_doc[key]:
            if _page_of(element_id) == loc["page"]:
                relevance.setdefault(chunk_id(*key, element_id), 1)
    for loc in locations:
        relevance[chunk_id(loc["document_id"], loc["document_version"], loc["element_id"])] = 2
    return relevance


def fact_question(kind: str, split: str, fact: dict[str, Any]) -> str:
    attrs = fact["attributes"]
    values = {**GRAMMAR[fact["family"]], "model": fact["model"], **attrs}
    if kind == "alarm":
        values["state"] = STATE[attrs["state"]]
    return TEMPLATES[kind][split].format(**values)


def build_queries(manifest: dict[str, Any], split: str) -> list[RetrievalQuery]:
    elements_by_doc = {
        (d["document_id"], d["document_version"]): d["elements"] for d in manifest["documents"]
    }
    queries = []
    for fact in manifest["facts"]:
        kind = fact["kind"]
        if kind not in TEMPLATES or fact["model"] is None or MODEL_SPLITS[fact["model"]] != split:
            continue
        locations = [loc for loc in fact["locations"] if loc["doc_status"] == "current"]
        user = "resp.maintenance" if kind == "electrical" else FAMILY_USERS[fact["family"]]
        queries.append(
            RetrievalQuery(
                query_id=fact["fact_id"],
                split=split,
                kind=kind,
                question=fact_question(kind, split, fact),
                user_id=user,
                model=fact["model"],
                gold=tuple(
                    chunk_id(loc["document_id"], loc["document_version"], loc["element_id"])
                    for loc in locations
                ),
                relevance=_relevance(locations, elements_by_doc),
            )
        )
    for i, (user, question) in enumerate(UNANSWERABLE[split], start=1):
        queries.append(
            RetrievalQuery(f"unanswerable/{split}/{i}", split, "unanswerable", question, user, None)
        )
    return queries
