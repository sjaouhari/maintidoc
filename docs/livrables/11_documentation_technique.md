# Documentation technique (L4.6)

Pour qui reprend ou audite le code. L'architecture détaillée et sa justification sont dans
[01_cadrage_architecture.md](01_cadrage_architecture.md) et `docs/DECISIONS.md` ; ce document donne la
carte du code, le chemin d'une requête et les points d'extension.

## 1. Vue d'ensemble

```
Interface Streamlit ─┐
Bot Telegram ────────┴─► API FastAPI (JWT, quotas, contrôle d'accès à l'affichage, décisions de tickets)
                              └─► Assistant (agent/service.py)
                                    ├─ intention (règles, 0 appel au modèle) et analyse de la photo (VLM)
                                    ├─ client MCP (jeton de l'utilisateur) ─► serveur MCP (SQLite)
                                    ├─ graphe de recherche LangGraph : outils texte / tableaux / figures
                                    │     └─ recherche filtrée par groupes (PGVector via LlamaIndex)
                                    ├─ fusion RRF → reranker → sélection → réponse JSON → vérification
                                    └─ brouillon de ticket → graphe d'approbation (interrupt, checkpoints chiffrés)
PostgreSQL + pgvector · MinIO · serveur VLM (simulé, Kaggle ou Ollama)
```

Le modèle ne reçoit jamais l'identité ni les groupes de l'utilisateur comme argument : les outils sont
liés à la session et en lecture seule ; la création de ticket passe uniquement par l'approbation.

## 2. Carte du code

| Paquet | Modules | Rôle |
|---|---|---|
| `maintidoc` | `config.py`, `schemas.py`, `text.py` | réglages (YAML + variables autorisées), contrats Pydantic partagés, normalisation du texte |
| `auth/` | `users.py`, `tokens.py`, `identities.py` | comptes de démonstration, jetons JWT, liaison des comptes Telegram |
| `corpus/` | `catalog.py`, `generate.py`, `pdf.py`, `photos.py`, `scan.py`, `manifest.py`… | génération déterministe du corpus fictif et de sa vérité terrain |
| `ingestion/` | `reader.py`, `extract.py`, `ocr.py`, `embedders.py`, `figures.py`, `pipeline.py`, `run.py` | lecteur LlamaIndex sur PyMuPDF, OCR Tesseract, embeddings, descriptions de figures, indexation |
| `storage/` | `vectors.py`, `metadata.py`, `objects.py` | PGVector (et son jumeau en mémoire), métadonnées PostgreSQL, MinIO |
| `retrieval/` | `search.py`, `fusion.py`, `rerank.py`, `retriever.py`, `query.py` | **seul** point de lecture de l'index (filtre par groupes), RRF, reranker, sélection |
| `vlm/` | `base.py`, `mock.py`, `transformers_backend.py`, `remote.py`, `structured.py`, `images.py`, `factory.py` | backends du modèle, limites des images, sortie JSON validée avec une réparation |
| `agent/` | `intent.py`, `vision.py`, `tools.py`, `graph.py`, `context.py`, `answering.py`, `verification.py`, `mcp_client.py`, `tickets.py`, `checkpoints.py`, `budgets.py`, `prompts.py`, `service.py` | orchestration d'une demande (section 3) |
| `security/` | `approval.py`, `egress.py` | jetons d'approbation HMAC, liste blanche des sorties réseau |
| `api/` | `app.py`, `main.py`, `quotas.py`, `uploads.py` | routes, assemblage des services de production, quotas, chargement de PDF |
| `ui/`, `bot/` | `app.py`, `client.py` ; `conversation.py`, `main.py` | clients de l'API, sans aucune règle propre |
| `observability/` | `logs.py` | journaux JSON de métadonnées |
| `training/`, `evaluation/` | `reranker_data.py` ; `retrieval_eval.py`, `scenarios.py`, `scenario_eval.py`… | données du reranker, bancs d'évaluation |
| `services/` | `mcp_maintenance/`, `vlm_server/` | serveur MCP (FastMCP, SQLite), serveur VLM pour Kaggle |

Autres dossiers : `prompts/` (prompts versionnés et figés par empreinte), `configs/settings.yaml`,
`data/catalog/` (vérité terrain versionnée), `training/reranker/` et `notebooks/` (Kaggle),
`eval/reports/` (rapports réels), `tests/{unit,security,integration}/`.

## 3. Chemin d'une question (`POST /v1/ask`)

1. **API** : jeton JWT vérifié, quota horaire et plafond GPU journalier, photo vérifiée (octets, taille,
   format), identifiant de requête.
2. **Intention** (`intent.py`) : historique ou ticket demandé, repères et modèles cités, demande à
   risque (contournement de sécurité, travail sous tension sans habilitation → refus sans appel au
   modèle).
3. **Photo** (`vision.py`, prompt `visual_analysis`) : qualité, modèle et repère lus sur la plaque,
   voyants. Un repère ne vient que d'une plaque lisible.
4. **Décision avant recherche** (`answering.py`) : photo inexploitable ou plaque illisible sans modèle
   dans la question → précision demandée.
5. **MCP** (`mcp_client.py`) : si l'historique ou un ticket est demandé avec un repère, appels au serveur
   MCP avec le jeton de l'utilisateur ; le serveur vérifie lui-même jeton et famille.
6. **Recherche** (`graph.py`, `tools.py`) : le modèle choisit ses outils (prompt `tool_selection`) ;
   chaque outil appelle `retrieval/search.py` avec le filtre de groupes de l'utilisateur et, si le modèle
   de l'équipement est connu, un filtre de modèle. La photo ajoute une recherche image → image.
7. **Fusion et sélection** (`retriever.py`) : RRF (k = 60), 30 candidats, reranker, seuil propre au
   reranker, 6 passages + 2 images au plus ; une version remplacée n'est gardée qu'à défaut de la
   version en vigueur. Rien au-dessus du seuil → preuves insuffisantes.
8. **Réponse** (prompt `answer`, `context.py`) : documents, texte OCR, historique et observations dans des
   blocs délimités, neutralisés ; sortie JSON validée par Pydantic.
9. **Vérification** (`verification.py`) : citations présentes dans les preuves et accessibles, canaris,
   repères non inventés, pourcentages de confiance interdits, puis prompt `evidence_check` ; un échec →
   une nouvelle tentative, puis repli prudent (preuves insuffisantes).
10. **Ticket** (`tickets.py`) : brouillon (prompt `ticket_draft`), rejeté s'il recopie une injection ;
    le graphe d'approbation s'arrête sur `interrupt()`, état chiffré dans PostgreSQL.
11. **API** : chaque citation est revérifiée pour l'utilisateur (sinon HTTP 500, réponse bloquée),
    journal de métadonnées, réponse avec `meta` (modèle, prompts, reranker, index, appels, durée,
    secondes GPU).

Décision sur un brouillon (`POST /v1/tickets/{id}/decision`) : l'API vérifie que l'empreinte lue est
celle du brouillon en attente, crée un jeton d'approbation (utilisateur, empreinte, requête, nonce,
10 min) et reprend le graphe ; seul le nœud de création appelle `create_ticket`, que le serveur MCP
refuse sans jeton valide. Côté API, une seconde approbation ne trouve plus de brouillon en attente
(404) ; côté serveur MCP, le rejeu d'un même jeton renvoie le ticket existant (`duplicate=true`).

## 4. Contrats principaux (`schemas.py`)

- `AnswerOutput` : `status` (`answered | needs_clarification | insufficient_evidence | refused`),
  `answer`, `claims` typées (`source | visual_observation | hypothesis`), `citations`
  (`document_id`, `document_version`, `page`, `element_id`), `uncertainties`,
  `clarification_question`, `proposed_action`. Aucun pourcentage de confiance.
- `AgentResponse` : sortie + brouillon, empreinte, historique, tickets ouverts, avis, `meta` (`RunMeta`).
- Identifiants d'éléments : `page_{n}`, `para_{page}_{n}`, `table_{page}_{n}`, `figure_{page}_{n}` ;
  repères `EQ-<modèle>-<nn>`.

## 5. Configuration

`configs/settings.yaml` (aucun secret) + variables d'environnement autorisées (`ENV_OVERRIDES` dans
`config.py` : `VLM_BACKEND`, `VLM_REMOTE_URL`, `VLM_REMOTE_MODEL`, `EMBEDDER`, `RERANKER`,
`LOG_CONTENT`, `USER_REQUESTS_PER_HOUR`, hôtes des services). Les secrets (`JWT_SECRET`,
`APPROVAL_SECRET`, `CHECKPOINT_SECRET`, `USER_HASH_SALT`, `DEMO_PASSWORD`, `BOT_API_KEY`,
`TELEGRAM_BOT_TOKEN`, mots de passe des services, clé du VLM) ne sont lus que par `get_secret()`. Les
réglages refusent les valeurs qui assoupliraient une limite du cahier des charges.

## 6. Étendre

| Besoin | Où intervenir |
|---|---|
| Nouveau backend de modèle | classe avec `model_id`, `model_revision`, `generate(VLMRequest)` dans `vlm/`, branchée dans `vlm/factory.py` ; l'hôte rejoint la liste blanche |
| Nouveau prompt ou nouvelle version | `prompts/<id>_v2.yaml`, version choisie dans `settings.yaml`, `prompts/versions.lock.json` mis à jour (test) |
| Nouvel outil de recherche | `agent/tools.py`, toujours par `retrieval/search.py` (test d'architecture : aucun autre module ne lit l'index) |
| Nouvel outil MCP | `services/mcp_maintenance/` : autorisation dans le service, jamais d'argument d'identité |
| Nouveau document | onglet de chargement (responsable) ou catalogue + `make corpus` + `make ingest` |
| Reranker adapté | poids dans `models/reranker-finetuned/`, révision et seuil dans `settings.yaml` (D-052, D-054) |

## 7. Tests

| Commande | Contenu |
|---|---|
| `make test` | tests unitaires et de sécurité, sans réseau (pytest-socket), sans GPU ni téléchargement (VLM simulé, embeddings factices) |
| `make test-security` | une ou plusieurs vérifications par règle de sécurité (voir [08_securite_v4.md](08_securite_v4.md)) |
| `make test-integration` | pile Docker réelle : ingestion, index, API, parcours MCP et approbation |
| `make lint` | ruff, format, mypy strict |
| `make eval-retrieval`, `make eval` | bancs d'évaluation (voir [07_evaluation_v4.md](07_evaluation_v4.md)) |
