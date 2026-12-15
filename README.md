# MaintiDoc

Assistant documentaire multimodal et agentique pour les techniciens de maintenance (projet intégrateur
d'IA générative multimodale, EMSI, travail individuel).

Un technicien pose une question en français, avec ou sans photo du panneau de commande. MaintiDoc répond
**uniquement** à partir des documents auxquels il a accès, en citant le document, la version, la page et
l'élément (paragraphe, tableau, figure). Si les preuves manquent, il le dit ou pose une question de
précision. Il ne pilote aucune machine, ne garantit aucun diagnostic et ne remplace ni les procédures de
sécurité ni un intervenant habilité.

Toutes les données sont **fictives** : utilisateurs, équipements, documents, marques « (fictif) ».

## État d'avancement

Le projet suit les quatre étapes de la feuille de route (détail dans [docs/PLAN.md](docs/PLAN.md)) :

| Version | Étape | État |
|---|---|---|
| V1 | RAG agentique multimodal | livrée (voir ci-dessous) |
| V2 | Multimodalité et fine-tuning du reranker | données et notebook prêts ; entraînement à lancer sur GPU Kaggle |
| V3 | Orchestration agentique, MCP, validation humaine des tickets | livrée (voir ci-dessous) |
| V4 | Bot Telegram, sécurité, déploiement, évaluation complète | code, tests et documentation faits ; série d'évaluation à lancer |

Les étapes qui demandent un GPU, un compte Telegram ou la pile complète sont listées dans
[docs/PLAN.md](docs/PLAN.md) (points 🧑). Aucun chiffre n'est publié sans exécution réelle enregistrée
dans `eval/reports/`.

## Ce que fait la version V1

- **Indexation multimodale** : un lecteur LlamaIndex (sur PyMuPDF, avec OCR Tesseract pour les pages
  numérisées) découpe chaque PDF en pages, paragraphes, tableaux et figures. Les textes sont encodés par
  `BAAI/bge-m3`, les pages et figures par CLIP (`clip-ViT-B-32` + encodeur texte multilingue). Vecteurs
  et métadonnées dans **PGVector** (PostgreSQL), fichiers dans MinIO. Avec un VLM réel, chaque figure
  reçoit une description générée, indexée avec sa légende.
- **RAG agentique** : le modèle choisit ses outils de recherche (LangChain) parmi trois outils en lecture
  seule (texte, tableaux, figures) ; LangGraph les exécute. Les résultats sont fusionnés (RRF), reclassés
  par `BAAI/bge-reranker-v2-m3`, puis la réponse est rédigée en JSON validé et vérifiée (citations,
  canaris, repères d'équipement, contrôle des preuves par le modèle).
- **Contrôle d'accès deux fois** : filtre par groupes dans la seule fonction de recherche, puis nouvelle
  vérification de chaque citation par l'API avant l'affichage.
- **API FastAPI** (JWT, quotas, journaux sans contenu) et **interface Streamlit** en français : connexion,
  question + photo, réponse avec références et pages citées, chargement d'un PDF par un responsable.

## Ce que la version V3 ajoute

- **Serveur MCP de maintenance** fictif (FastMCP, HTTP sur `/mcp`, sa propre base SQLite) avec les
  outils `get_equipment_history`, `get_open_tickets` et `create_ticket`. Il autorise **lui-même** chaque
  appel à partir du jeton de l'utilisateur (en-tête HTTP) et de la famille de l'équipement.
- **Historique et tickets ouverts** lus par MCP quand la question les demande et cite un repère
  d'équipement (`EQ-PC200-01`, …) ; l'historique est traité comme une donnée, jamais comme une
  instruction.
- **Brouillon de ticket et validation humaine** : le graphe LangGraph s'arrête sur `interrupt()` ; le
  technicien approuve, modifie ou rejette. Le ticket n'est créé qu'avec un jeton d'approbation lié à
  l'utilisateur et au contenu exact (10 min, usage unique, rejeu sans doublon).
- **Checkpoints chiffrés** dans PostgreSQL, purgés après 30 jours ; plafond journalier de secondes GPU.

Détails, tests et script de démonstration :
[docs/livrables/05_orchestration_mcp_v3.md](docs/livrables/05_orchestration_mcp_v3.md).

## Ce que la version V4 ajoute

- **Bot Telegram** (aiogram) : questions, photos, historique, tickets et approbation depuis Telegram.
  Le compte Telegram est lié à un compte MaintiDoc par un code à usage unique obtenu dans l'interface
  web ; le bot n'a que les droits de l'utilisateur lié et passe par les mêmes contrôles de l'API.
- **Sécurité** : une ou plusieurs vérifications automatiques par règle (`tests/security/`), dont un
  modèle « crédule » qui obéit à toutes les injections : rien ne passe. Intégration continue GitHub
  Actions : ruff, mypy, tests, gitleaks, pip-audit.
- **Évaluation** : 150 scénarios générés depuis la vérité terrain (texte, images, MCP, sources absentes
  ou contradictoires, accès et validation humaine, injections), exécutés contre l'API ; rapport des
  indicateurs du cahier des charges dans `eval/reports/`, journalisé dans MLflow.
- **Déploiement** : Docker Compose complet, versions figées, publication et retour arrière par
  étiquettes (`make release`, `make rollback`).
- **Documentation** : guide utilisateur, documentation technique, fiche de limites, script de
  démonstration et liste de contrôle de la soutenance.

## Architecture

```
Streamlit ─┐
Telegram ──┴─► FastAPI (JWT, quotas, contrôle d'accès à l'affichage, décisions sur les tickets)
                   └─► Agent : analyse de la photo → choix des outils (LangGraph ToolNode)
                          ├─ search_documents / search_tables / search_figures ─► PGVector (LlamaIndex)
                          ├─ fusion RRF → reranker → sélection (6 passages + 2 images)
                          ├─ VLM : simulé | Kaggle (Qwen2.5-VL-7B 4 bits) | Ollama
                          ├─ client MCP (un par requête, jeton de l'utilisateur) ─► serveur MCP (SQLite)
                          └─ graphe d'approbation : review (interrupt) → create | reject
PostgreSQL + pgvector : métadonnées, vecteurs, checkpoints chiffrés · MinIO : PDF, pages, figures
```

Choix et justifications : [docs/DECISIONS.md](docs/DECISIONS.md). Cadrage et architecture détaillés :
[docs/livrables/01_cadrage_architecture.md](docs/livrables/01_cadrage_architecture.md).

## Prérequis

- Windows, macOS ou Linux ; **aucun GPU nécessaire** sur le poste.
- [uv](https://docs.astral.sh/uv/) (Python 3.11 est installé par uv), GNU make, Docker Desktop
  (7 Go de mémoire pour sa machine virtuelle).
- Pour un VLM réel : un compte Kaggle (GPU T4) ou Ollama.

## Installation

```bash
uv sync                      # environnement Python 3.11, dépendances figées
cp .env.example .env         # puis remplacer chaque valeur « change-me » par une valeur aléatoire
make test                    # tests unitaires et de sécurité, sans réseau ni GPU
```

Le fichier `.env` n'est jamais versionné. `DEMO_PASSWORD` est le mot de passe des trois comptes de
démonstration.

## Procédure d'exécution V1

Démarrer Docker Desktop, puis :

```bash
make up          # PostgreSQL (pgvector) et MinIO
make corpus      # génère les 38 PDF et 120 photos fictifs dans data/generated/ (déterministe)
make ingest      # construit l'image si besoin et indexe le corpus dans Docker (OCR, BGE-M3, CLIP)
make app         # démarre le serveur MCP (port 8100), l'API (port 8000) et l'interface (port 8501)
```

Ouvrir <http://127.0.0.1:8501> et se connecter avec l'un des comptes :

| Compte | Rôle | Groupes |
|---|---|---|
| `tech.pompes` | technicien | `maint_pompes` |
| `tech.compresseurs` | technicien | `maint_compresseurs` |
| `resp.maintenance` | responsable (peut charger un PDF) | les deux familles + `habilitation_electrique` |

La documentation interactive de l'API est sur <http://127.0.0.1:8000/docs>. `make down` arrête tout.

Pour la V3, poser une question qui cite un repère d'équipement et demande un ticket, par exemple
« Le voyant TEMP orange est allumé sur la pompe EQ-PC200-01 : quel est l'historique, et prépare un
ticket. », puis approuver, modifier ou rejeter le brouillon sous la réponse. La base du serveur MCP est
`data/mcp/maintenance.sqlite` (la supprimer remet les données de démonstration à zéro).

Sur un portable avec peu de mémoire, `RERANKER=none` dans `.env` économise environ 2 Go (le
reclassement est alors désactivé, ce qui baisse la qualité de la recherche).

### Choisir le modèle de langage

Par défaut le VLM est **simulé** (`VLM_BACKEND=mock`) : sorties déterministes, conformes au schéma, qui
citent le premier passage retrouvé. Il sert aux tests et à démontrer le pipeline, pas à juger la
qualité des réponses. Pour un vrai modèle, dans `.env` :

- **Kaggle (T4)** : lancer `notebooks/kaggle_vlm_server.ipynb`, puis
  `VLM_BACKEND=remote`, `VLM_REMOTE_URL=<url du tunnel>/v1`, `VLM_API_KEY=<clé affichée>`.
- **Ollama** : `ollama pull qwen2.5vl:7b` (lent sans GPU), puis `VLM_BACKEND=remote`,
  `VLM_REMOTE_URL=http://host.docker.internal:11434/v1`, `VLM_REMOTE_MODEL=qwen2.5vl:7b`,
  `VLM_API_KEY=ollama` (valeur quelconque).

Puis `make app` de nouveau. Avec un VLM réel, `make ingest` génère aussi les descriptions des figures.

## Commandes

| Commande | Rôle |
|---|---|
| `make test` | tests unitaires et de sécurité (sans réseau, GPU ni téléchargement de modèle) |
| `make test-security` | tests de sécurité seuls |
| `make test-integration` | tests sur la pile Docker (`make up`, `make ingest`, `make app` d'abord) |
| `make lint` | ruff + mypy strict |
| `make bot` | ajoute le bot Telegram (`BOT_API_KEY` et `TELEGRAM_BOT_TOKEN` dans `.env`) |
| `make eval-retrieval` | métriques de recherche (Recall@5, nDCG@5, MRR@10) dans `eval/reports/` |
| `make reranker-data` / `make eval-reranker` | données d'adaptation du reranker / comparaison aucun, base, adapté |
| `make eval` | les 150 scénarios contre l'API démarrée (relever `USER_REQUESTS_PER_HOUR`, voir L4.5) |
| `make mlflow-log` | indexe les rapports de `eval/reports/` dans MLflow (`eval/mlflow.db`) |
| `make release TAG=…` / `make rollback TAG=…` | étiqueter l'image / revenir à une version (voir L4.3) |

## Organisation du dépôt

```
src/maintidoc/
  ingestion/   lecteur LlamaIndex (PyMuPDF + OCR), embeddings, descriptions de figures, pipeline
  storage/     PGVector (LlamaIndex), métadonnées PostgreSQL, fichiers MinIO
  retrieval/   recherche filtrée par groupes (seul point de lecture de l'index), RRF, reranker
  agent/       intention, analyse de photo, outils et graphe de recherche, réponse et vérification,
               client MCP, brouillon et graphe d'approbation des tickets, checkpoints chiffrés
  vlm/         backends simulé, Transformers (Kaggle), distant (OpenAI-compatible, Ollama)
  api/  ui/    FastAPI, Streamlit
  bot/         bot Telegram (conversation testable sans Telegram + couche aiogram)
  auth/        comptes, jetons JWT, liaison des comptes Telegram
  evaluation/  bancs de recherche et des 150 scénarios, relevé des ressources, MLflow
  training/    données d'adaptation du reranker (entraînement : training/reranker/, notebooks/)
  security/    jetons d'approbation, liste blanche des sorties réseau
services/
  mcp_maintenance/  serveur MCP de maintenance (FastMCP, SQLite)
  vlm_server/       serveur VLM pour Kaggle
prompts/       prompts versionnés (empreintes figées dans versions.lock.json)
data/catalog/  vérité terrain du corpus fictif (le corpus généré n'est pas versionné)
tests/         unit/, security/ (règles de sécurité), integration/ (pile Docker)
eval/reports/  rapports d'évaluation réels (versionnés)
docs/          PLAN, DECISIONS, livrables
```

## Livrables

- L1.1 [Cadrage et architecture](docs/livrables/01_cadrage_architecture.md)
- L1.6 [Rapport de tests documentaires et d'accès](docs/livrables/02_rapport_tests_v1.md)
- Activité Partie I : [note technique](docs/livrables/03_note_technique_rag.md)
- [Script de démonstration V1](docs/livrables/04_demo_v1.md)
- L3.1 à L3.6 [Orchestration agentique, MCP et validation humaine](docs/livrables/05_orchestration_mcp_v3.md)
- L2.1 à L2.6 [Multimodalité et fine-tuning du reranker](docs/livrables/06_finetuning_v2.md)
- L4.5 [Évaluation par scénarios](docs/livrables/07_evaluation_v4.md)
- L4.4 [Sécurité et intégration continue](docs/livrables/08_securite_v4.md)
- L4.3 [Déploiement, versions et retour arrière](docs/livrables/09_deploiement_v4.md)
- L4.6 [Documentation utilisateur](docs/livrables/10_documentation_utilisateur.md),
  [documentation technique](docs/livrables/11_documentation_technique.md),
  [fiche de limites](docs/livrables/12_fiche_limites.md)
- L4.7 [Démonstration finale et liste de contrôle de la soutenance](docs/livrables/13_demo_soutenance.md)

Le cahier des charges et les supports de l'enseignant (`docs/brief.pdf`, `docs/sources/`) ne sont pas
versionnés.
