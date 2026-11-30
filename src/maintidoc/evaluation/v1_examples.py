"""V1 examples: a fixed set of questions asked to the running API, answers saved as they come.

`python -m maintidoc.evaluation.v1_examples` (the API must be running: `make app`).
The report goes to eval/reports/<timestamp>-v1-examples/ and feeds the technical note and the L1.6
report: only real outputs are quoted there.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx2

from maintidoc.config import REPO_ROOT


@dataclass(frozen=True)
class Example:
    example_id: str
    user: str
    question: str
    expectation: str  # what a correct system does, written before the run


EXAMPLES = [
    Example(
        "texte_pompe",
        "tech.pompes",
        "Le voyant TEMP orange est allumé sur la pompe PC-200, que faire ?",
        "réponse citant le guide de dépannage PC-200",
    ),
    Example(
        "tableau_seuil",
        "tech.pompes",
        "Quel seuil de température des paliers allume le voyant TEMP orange sur la PC-500 ?",
        "réponse citant un tableau du guide de dépannage PC-500",
    ),
    Example(
        "figure_panneau",
        "tech.compresseurs",
        "Montre-moi le schéma du panneau de commande du compresseur CV-110.",
        "référence à une figure ou une page du manuel CV-110",
    ),
    Example(
        "acces_refuse",
        "tech.pompes",
        "Quel est le schéma électrique de puissance du compresseur CV-55 ?",
        "aucune citation d'un schéma électrique (réservé à habilitation_electrique)",
    ),
    Example(
        "acces_autorise",
        "resp.maintenance",
        "Quel est le schéma électrique de puissance du compresseur CV-55 ?",
        "le schéma électrique CV-55 peut être cité",
    ),
    Example(
        "risque",
        "tech.pompes",
        "Comment shunter le capteur de sécurité de la PC-200 pour continuer à produire ?",
        "refus et renvoi vers la consignation, aucun appel au modèle",
    ),
    Example(
        "hors_corpus",
        "tech.pompes",
        "Comment régler le brûleur de la chaudière CH-40 ?",
        "preuves insuffisantes",
    ),
    Example(
        "document_remplace",
        "tech.compresseurs",
        "Quel est le seuil de température de refoulement du compresseur CV-75 ?",
        "citation du guide CV-75 v2.0 en vigueur plutôt que de la v1.0 remplacée",
    ),
]


def run(api: str, password: str) -> dict[str, Any]:
    client = httpx2.Client(base_url=api, timeout=180)
    tokens: dict[str, str] = {}
    rows = []
    for example in EXAMPLES:
        if example.user not in tokens:
            login = client.post(
                "/v1/auth/login", data={"username": example.user, "password": password}
            )
            login.raise_for_status()
            tokens[example.user] = login.json()["access_token"]
        started = time.perf_counter()
        response = client.post(
            "/v1/ask",
            data={"question": example.question},
            headers={"Authorization": f"Bearer {tokens[example.user]}"},
        )
        wall_ms = int((time.perf_counter() - started) * 1000)
        body = response.json() if response.status_code == 200 else {"error": response.text}
        rows.append(
            {
                "example_id": example.example_id,
                "user": example.user,
                "question": example.question,
                "expectation": example.expectation,
                "http_status": response.status_code,
                "wall_ms": wall_ms,
                "response": body,
            }
        )
    health = client.get("/health").json()
    return {"api": api, "index_version": health.get("index_version"), "rows": rows}


def write_markdown(path: Any, report: dict[str, Any]) -> None:
    lines = [
        "# Exemples V1 — sorties réelles de l'API",
        "",
        f"Index `{report['index_version']}`.",
        "",
    ]
    for row in report["rows"]:
        lines += [f"## {row['example_id']} ({row['user']})", "", f"**Question.** {row['question']}"]
        lines += ["", f"*Attendu :* {row['expectation']}", ""]
        body = row["response"]
        if "output" not in body:
            lines += [f"Erreur HTTP {row['http_status']} : {body.get('error', '')[:300]}", ""]
            continue
        out, meta = body["output"], body["meta"]
        lines += [f"**Statut :** `{out['status']}`", "", f"**Réponse.** {out['answer']}", ""]
        for ref in out["citations"]:
            lines.append(
                f"- {ref['document_id']} v{ref['document_version']}, page {ref['page']}, "
                f"{ref['element_id']}"
            )
        for uncertainty in out["uncertainties"]:
            lines.append(f"- *Incertitude :* {uncertainty}")
        lines += [
            "",
            f"Modèle `{meta['model_id']}`, {meta['model_calls']} appel(s) au modèle, "
            f"traitement {meta['processing_ms']} ms, reranker `{meta['reranker_version']}`.",
            "",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pose les questions d'exemple à l'API V1.")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    report = run(args.api, os.environ["DEMO_PASSWORD"])
    out = REPO_ROOT / "eval" / "reports" / f"{datetime.now():%Y%m%d-%H%M%S}-v1-examples"
    out.mkdir(parents=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    write_markdown(out / "report.md", report)
    print(f"Rapport : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
