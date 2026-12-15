# Déploiement, versions et retour arrière (L4.3)

Guide d'installation depuis un clone neuf, liste des versions figées et procédure de publication et de
retour arrière. Tout tourne sur un poste **sans GPU** ; le VLM réel est optionnel (Kaggle ou Ollama).

## 1. Prérequis

| Outil | Rôle |
|---|---|
| [uv](https://docs.astral.sh/uv/) | installe Python 3.11 et les dépendances figées |
| GNU make | raccourcis (`make help`) ; sous Windows : `winget install ezwinports.make` |
| Docker Desktop | PostgreSQL + pgvector, MinIO, serveur MCP, API, interface, bot ; prévoir 7 Go pour sa machine virtuelle |
| Git | récupération du dépôt |

Sur un portable de 14 Go de mémoire, fermer les autres applications avant `make ingest` et `make app`
(les modèles d'embedding et le reranker sont chargés en mémoire). `RERANKER=none` dans `.env` économise
environ 2 Go, au prix de la qualité de la recherche.

## 2. Installation depuis un clone neuf

```bash
git clone https://github.com/sjaouhari/maintidoc.git
cd maintidoc
uv sync                      # crée .venv (Python 3.11) avec les versions exactes de uv.lock
cp .env.example .env         # PowerShell : Copy-Item .env.example .env
make test                    # tests unitaires et de sécurité : aucun réseau, GPU ni modèle
```

Dans `.env`, remplacer chaque valeur `change-me…` par une valeur aléatoire distincte, par exemple :

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`.env` n'est jamais versionné (test `tests/security/test_secrets.py`). `DEMO_PASSWORD` est le mot de
passe des trois comptes de démonstration ; `BOT_API_KEY` et `TELEGRAM_BOT_TOKEN` ne servent qu'au bot.

Démarrer Docker Desktop, puis :

```bash
make up          # PostgreSQL (pgvector) et MinIO
make corpus      # 38 PDF et 120 photos fictifs dans data/generated/ (déterministe)
make ingest      # construit l'image si besoin, indexe le corpus (OCR, BGE-M3, CLIP) — long au 1er lancement
make app         # serveur MCP (8100), API (8000), interface web (8501)
make bot         # facultatif : ajoute le bot Telegram (voir la documentation utilisateur)
```

Vérifications :

- <http://127.0.0.1:8000/health> renvoie `{"status": "ok", "index_version": "..."}` ;
- <http://127.0.0.1:8501> affiche la page de connexion ;
- `make test-integration` passe sur la pile démarrée.

`make down` arrête tout. Tous les ports sont liés à `127.0.0.1` : rien n'est exposé sur le réseau local.

## 3. Services

| Service | Port | Mémoire max. | Rôle |
|---|---|---|---|
| `postgres` | 5432 | 512 Mo | métadonnées, vecteurs (pgvector), checkpoints chiffrés, liaisons Telegram |
| `minio` | 9000, 9001 | 512 Mo | PDF, images de pages et de figures |
| `mcp` | 8100 | 256 Mo | serveur MCP de maintenance (SQLite `data/mcp/maintenance.sqlite`) |
| `api` | 8000 | 6 Go | FastAPI, agent, modèles d'embedding et reranker |
| `ui` | 8501 | 512 Mo | Streamlit (ne détient aucun secret) |
| `bot` | aucun | 256 Mo | bot Telegram en *long polling* (profil `bot`) |
| `app` (tâches) | aucun | 4 Go | ingestion et évaluations ponctuelles (profil `jobs`) |

## 4. Versions enregistrées

| Élément | Où la version est figée |
|---|---|
| Python et dépendances | `pyproject.toml` (épinglage exact `==`) et `uv.lock` ; Python 3.11 |
| Modèles Hugging Face | `configs/settings.yaml` : identifiant, révision (commit) et licence de BGE-M3, des deux CLIP, du reranker et des VLM |
| Reranker adapté (V2) | `models/reranker-finetuned/`, révision = début de l'empreinte SHA-256 des poids, vérifiée au chargement |
| Prompts | `prompts/*_v1.yaml` et empreintes dans `prompts/versions.lock.json` (un prompt modifié sans nouvelle version fait échouer les tests) |
| Images Docker | PostgreSQL et MinIO épinglés par empreinte (`@sha256:…`) ; image applicative construite depuis `python:3.11.14-slim-bookworm` et uv 0.10.7 |
| Corpus et index | `data/index/index_manifest.json` : `corpus_version` (empreinte du catalogue, de la graine et du code du générateur) et `index_version` |
| Chaque réponse | `meta` : modèle et révision, versions des prompts, reranker, version de l'index, appels, durée, secondes GPU |
| Actions de CI | épinglées par commit dans `.github/workflows/ci.yml` |

## 5. Publication et retour arrière

Le code, les réglages et les prompts sont montés **en lecture seule** depuis le dépôt dans les
conteneurs ; l'image applicative fige les dépendances (Python, Tesseract, PyTorch CPU). Une version
publiée est donc la paire **étiquette Git + étiquette d'image** portant le même nom.

Publier une version (pile arrêtée ou démarrée) :

```bash
make test && make lint
git tag -a v4.0.0 -m "MaintiDoc V4"
make release TAG=v4.0.0      # étiquette l'image maintidoc-app:latest en maintidoc-app:v4.0.0
git push origin main --tags
```

Revenir à une version antérieure (aucune version n'est encore étiquetée : la première sera `v4.0.0`,
les noms ci-dessous sont des exemples) :

```bash
git checkout v3.0.0          # code, réglages et prompts de la version
make rollback TAG=v3.0.0     # redémarre l'application sur l'image maintidoc-app:v3.0.0, sans reconstruire
```

Revenir à la version courante : `git checkout main`, puis `make app`. Les données (volumes PostgreSQL et
MinIO, base MCP) ne sont pas versionnées : si le format de l'index a changé entre deux versions,
relancer `make ingest` après le retour arrière.

## 6. Remise à zéro des données de démonstration

- Tickets et historique MCP : arrêter la pile, supprimer `data/mcp/maintenance.sqlite`, relancer
  `make app` (la base est recréée depuis le catalogue).
- Index : `make ingest` reconstruit l'index à partir de `data/generated/`.
