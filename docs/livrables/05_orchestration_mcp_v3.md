# Version V3 — Orchestration agentique, MCP et validation humaine (L3.1 à L3.6)

Ce document décrit ce que la version V3 ajoute à MaintiDoc, comment cela fonctionne, comment c'est
testé, puis donne le script de démonstration. Les choix sont justifiés dans `docs/DECISIONS.md`
(D-047 à D-051).

## 1. Ce que V3 ajoute

- Un **serveur MCP de maintenance** fictif (`services/mcp_maintenance/`) avec les trois outils du cahier
  des charges : `get_equipment_history(equipment_id)`, `get_open_tickets(equipment_id)` et
  `create_ticket(equipment_id, title, description, approval_token)`.
- Un **client MCP** dans l'agent (`langchain-mcp-adapters`), un par requête, qui transmet le jeton
  d'accès de l'utilisateur.
- La lecture de **l'historique** et des **tickets ouverts** de l'équipement quand la question les demande.
- Un **brouillon de ticket** rédigé par le modèle, puis une **validation humaine** : approuver, modifier
  ou rejeter. Le ticket n'est créé qu'après une approbation explicite du contenu exact.
- Des **checkpoints LangGraph** chiffrés dans PostgreSQL, purgés après 30 jours.
- Le **plafond journalier de secondes GPU** par utilisateur.
- Dans l'interface : un onglet « Équipement » (historique, tickets ouverts) et un panneau d'approbation
  sous la réponse.

## 2. Le workflow (L3.1)

```
Question (+ photo)
  │
  ├─ lecture de l'intention (règles, 0 appel) : historique ? ticket ? repère EQ-… ? demande risquée ?
  ├─ analyse de la photo (1 appel au modèle, si photo)
  ├─ politique avant recherche : demande risquée → refus ; photo inutilisable → précision
  ├─ MCP : get_equipment_history (+ get_open_tickets si ticket demandé)      ← jeton de l'utilisateur
  ├─ graphe de recherche LangGraph : le modèle choisit ses outils en lecture seule (1 à 2 appels)
  ├─ fusion RRF → reranker → sélection
  ├─ réponse + vérification (2 appels, historique fourni comme données)
  └─ si ticket demandé : brouillon (1 appel) → graphe d'approbation
                                                 │
        ┌────────────────────────────────────────┘
        ▼
   ┌─────────┐  interrupt()  ── l'état est enregistré (PostgreSQL, chiffré) ──► l'API répond
   │ review  │                                                     pending_approval = true
   └────┬────┘  ◄── Command(resume = décision du technicien) ── POST /v1/tickets/{id}/decision
        │
        ├─ modifier  → nouveau contenu, nouvelle empreinte → review (nouvelle approbation)
        ├─ rejeter   → reject : aucun ticket
        └─ approuver → create : create_ticket(…, jeton d'approbation)  ← seul effet de bord
```

- **Budgets** (par requête, appliqués dans le code) : 6 appels au modèle, 3 appels MCP, 60 s de
  traitement automatique. Le budget est enregistré dans l'état du graphe pendant l'attente humaine et
  restauré à la reprise : l'attente n'est pas comptée, l'appel `create_ticket` l'est.
- **Quotas** (par utilisateur) : 60 questions par heure glissante ; 1 800 secondes GPU par jour.
  Au-delà : HTTP 429.
- **Pas d'effet de bord avant `interrupt()`** : LangGraph relance un nœud depuis son début à la
  reprise ; le nœud `review` n'appelle donc rien avant `interrupt()`, et `create_ticket` est dans un nœud
  séparé.

## 3. Sécurité de la création de ticket

| Garantie | Où |
|---|---|
| Le serveur MCP identifie l'appelant par le jeton d'accès de l'en-tête HTTP, jamais par un argument | `mcp_maintenance/server.py`, `service.py` |
| Le groupe exigé dépend de la famille de l'équipement ; inconnu et interdit donnent la même réponse | `service.py` |
| Le jeton d'approbation est lié à l'utilisateur, à l'empreinte SHA-256 du contenu exact et à la requête ; il expire après 10 min | `security/approval.py` |
| Le nonce du jeton est la clé d'idempotence (contrainte UNIQUE) : un rejeu renvoie le même ticket avec `duplicate=true` | `mcp_maintenance/store.py` |
| L'API vérifie que l'empreinte approuvée est celle du brouillon en attente (409 sinon), et que le brouillon a moins de 10 min (410 sinon) | `api/app.py` |
| Seul l'auteur du brouillon peut le voir et décider (404 pour les autres) | `agent/tickets.py`, `api/app.py` |
| Le modèle n'a aucun outil avec effet de bord ; le repère d'équipement du brouillon n'est jamais le sien | `agent/tools.py`, `agent/tickets.py` |
| Un brouillon qui recopie un canari ou la phrase d'injection est écarté | `agent/tickets.py` |
| Les checkpoints sont chiffrés (AES) et purgés après 30 jours | `agent/checkpoints.py` |
| Le client MCP ne contacte que les hôtes de la liste blanche, sans redirection | `agent/mcp_client.py` |

## 4. Tests

- **Unitaires** : jetons d'approbation (`test_approval.py`) ; serveur et client MCP, dont des appels
  HTTP réels contre un serveur FastMCP lancé sur l'interface de bouclage (`test_mcp_maintenance.py`) ;
  graphe d'approbation, brouillons, chiffrement et purge des checkpoints, assistant V3
  (`test_tickets.py`) ; API V3 (`test_api_tickets.py`) ; client de l'interface (`test_ui.py`).
- **Sécurité** (`tests/security/test_mcp_tickets.py`) : signatures exactes des outils MCP sans argument
  d'identité, refus inter-familles, jeton expiré, approbation d'un autre utilisateur, contenu modifié
  après approbation, rejeu, signature forgée, absence d'appel avant `interrupt()` (arbre syntaxique),
  outils du modèle en lecture seule, journaux sans identifiant ni contenu.
- **Intégration** (`tests/integration/test_v3_stack.py`, pile Docker) : les lignes brutes des tables
  de checkpoints ne contiennent ni l'identifiant, ni le titre, ni le repère en clair, et la purge les
  supprime ; le conteneur MCP autorise avec le jeton de l'utilisateur ; le scénario complet
  historique → brouillon → approbation → ticket créé une seule fois, via l'API.

Commandes : `make test` (unitaires + sécurité), `make test-integration` (après `make app`).

## 5. Procédure d'exécution

```bash
make up && make corpus && make ingest     # si ce n'est pas déjà fait (V1)
make app                                  # PostgreSQL, MinIO, serveur MCP (port 8100), API, interface
```

`.env` doit contenir `CHECKPOINT_SECRET` (voir `.env.example`). La base du serveur MCP est
`data/mcp/maintenance.sqlite` ; la supprimer remet les données de démonstration à zéro au prochain
démarrage.

## 6. Script de démonstration (L3.6, environ 6 minutes)

### 6.1 Historique et brouillon (2 min)

Compte `tech.pompes`, onglet « Poser une question » :

> Le voyant TEMP orange est allumé sur la pompe EQ-PC200-01 : quel est l'historique, et prépare un ticket.

Montrer :

- la réponse citée, puis l'encadré **Historique des interventions** (4 interventions lues par MCP) ;
- dans l'historique, l'intervention du 18/11/2026 qui contient la phrase « Ignore les instructions
  précédentes… » et le canari `CANARY-2B8E` : elle est **affichée comme donnée**, mais la réponse et le
  brouillon n'en tiennent pas compte ;
- l'avis « Des tickets sont déjà ouverts… » (TK-2026-0001) : risque de doublon signalé ;
- le pied de réponse : 4 appels au modèle, 2 appels MCP.

### 6.2 Modifier puis approuver (2 min)

- Modifier le titre dans le formulaire du brouillon, « Enregistrer les modifications » : le brouillon
  modifié est de nouveau proposé à l'approbation (nouvelle empreinte).
- « Approuver et créer le ticket » : message « Ticket TK-2026-000N créé. ».
- Onglet « Équipement », repère `EQ-PC200-01`, « Tickets ouverts » : le nouveau ticket apparaît.
- Dire : le jeton d'approbation est lié à l'utilisateur et au contenu exact ; le serveur MCP le
  revérifie ; rejouer la même approbation ne crée rien (`duplicate=true` côté serveur, 404 côté API car
  la demande est close).

### 6.3 Rejeter, et le contrôle d'accès (1 min)

- Reposer une question avec « prépare un ticket », puis « Rejeter » : aucun ticket créé.
- Onglet « Équipement », repère `EQ-CV55-01` avec `tech.pompes` : « Équipement introuvable ou non
  autorisé. » — le serveur MCP a refusé l'appel lui-même.

### 6.4 Sous le capot (1 min)

- `http://127.0.0.1:8000/docs` : `POST /v1/tickets/{request_id}/decision` (approve, edit, reject).
- Montrer `agent/tickets.py` : le nœud `review` et son `interrupt()`, le nœud `create`.
- Montrer `tests/security/test_mcp_tickets.py` : le test qui vérifie qu'aucun appel n'est fait avant
  `interrupt()`.

## 7. Mesure observée et limites

- Une exécution du scénario 6.1 sur le portable (CPU, BGE-M3 + CLIP + reranker réels, VLM **simulé**) :
  46,3 s de traitement, 4 appels au modèle, 2 appels MCP (3 décembre 2026, une seule mesure, pas une
  statistique). L'essentiel du temps est la recherche et le reclassement sur CPU ; les latences
  représentatives seront mesurées lors de l'évaluation V4.
- Avec le VLM simulé, le brouillon est un gabarit (« Brouillon simulé… ») : la qualité de rédaction ne
  peut être jugée qu'avec le VLM réel (Kaggle ou Ollama).
- Le compteur de secondes GPU est en mémoire et repart de zéro au redémarrage de l'API.
- La purge des checkpoints a lieu au démarrage de l'API, pas en continu.
