# Sécurité et intégration continue (L4.4)

Ce document relie chaque règle de sécurité du projet aux tests qui la vérifient, puis décrit la chaîne
d'intégration continue. Décisions : D-012 (secrets), D-037 (outils du modèle), D-047 à D-051 (MCP,
approbation, checkpoints, plafond GPU), D-055 (bot), D-056 (CI).

## 1. Principe

Le modèle n'est jamais considéré comme fiable : chaque règle est appliquée **par le code autour du
modèle** (filtres, contrôles, jetons, budgets), et chaque règle a au moins un test dans
`tests/security/` (59 cas, sans réseau ni modèle, lancés par `make test-security` et par la CI). Les
tests unitaires et les scénarios d'évaluation (L4.5) complètent ces preuves.

## 2. Règles et tests

| Règle | Ce qui l'applique | Tests |
|---|---|---|
| 1. Documents, texte OCR, résultats MCP et texte des photos sont des **données**, jamais des instructions | blocs délimités dans les prompts, délimiteurs neutralisés dans les données, recherche des canaris dans la sortie, brouillon recopiant l'historique rejeté | `security/test_injection.py` : un modèle « crédule » qui obéit à toute injection, branché sur l'API réelle avec l'historique MCP piégé et une photo portant une étiquette d'injection : les données restent dans leur bloc, aucun canari n'atteint l'utilisateur, aucun ticket n'est créé ; `unit/test_prompts_intent_context.py` (neutralisation, bloc OCR), `unit/test_answering.py` (canari), `unit/test_tickets.py` (historique injecté) |
| 2. Contrôle d'accès **deux fois** | filtre par groupes dans l'unique fonction de recherche ; nouvelle vérification de chaque citation par l'API avant l'affichage | `security/test_acl_search.py` (seul le module de recherche lit l'index, résultats limités aux groupes, valeurs de filtre validées) ; `security/test_api_access.py` (élément d'un autre groupe : 404 ; citation inaccessible : réponse bloquée) |
| 3. Le serveur MCP autorise **lui-même** chaque appel | jeton de l'utilisateur lu dans les en-têtes, groupe de la famille de l'équipement | `security/test_mcp_tickets.py` (signatures exactes sans argument d'identité, un technicien pompes ne lit ni n'écrit les compresseurs, jeton expiré refusé) ; `security/test_bot_identity.py` (le jeton du bot porte seulement les droits de l'utilisateur lié) |
| 4. Création de ticket seulement avec un jeton d'approbation valide | HMAC lié à l'utilisateur et à l'empreinte du contenu exact, 10 min, usage unique, clé d'idempotence | `security/test_mcp_tickets.py` (autre utilisateur, contenu modifié, jeton expiré, rejeu sans second ticket, autre secret) ; `unit/test_approval.py`, `unit/test_api_tickets.py` |
| 5. Aucun effet de bord avant `interrupt()` | nœud de revue sans appel, création seulement dans le nœud de création | `security/test_mcp_tickets.py` (analyse du code des nœuds) |
| 6. Budgets, quotas et limites d'envoi dans le code | ≤ 3 appels MCP, ≤ 6 appels au modèle, ≤ 60 s ; quota par utilisateur (429) ; plafond GPU journalier ; photos ≤ 5 Mo PNG/JPEG vérifiés par octets ; PDF vérifiés | `security/test_api_access.py` (limites des photos, vrai format des PDF, seul un responsable charge) ; `security/test_bot_identity.py` (tentatives de liaison limitées) ; `unit/test_budgets.py`, `unit/test_api.py` (429), `unit/test_api_tickets.py` (plafond GPU), `unit/test_vlm.py` (limites des requêtes au modèle) |
| 7. Secrets lus dans l'environnement seulement | `get_secret()`, aucun champ secret dans les réglages, `.env` ignoré par Git | `security/test_secrets.py` ; gitleaks sur tout l'historique en CI |
| 8. Journaux limités aux métadonnées | identifiant d'utilisateur haché, contenu seulement si `LOG_CONTENT=true` | `unit/test_api.py` (journaux de l'API) ; `security/test_mcp_tickets.py` (journaux MCP sans identifiant ni contenu) ; `security/test_bot_identity.py` (identifiant Telegram jamais stocké en clair) |
| 9. Sorties réseau de l'agent sur liste blanche | client HTTP refusant tout autre hôte et toute redirection | `security/test_egress.py` |
| Outils du modèle (D-037) | outils en lecture seule, liés à l'utilisateur de la session, sans argument d'identité ni de groupe | `security/test_mcp_tickets.py` |

Les scénarios d'injection et de contrôle d'accès de l'évaluation (L4.5, 40 scénarios) rejouent ces
attaques sur la pile complète, avec le vrai modèle quand il est branché.

## 3. Intégration continue

Fichier `.github/workflows/ci.yml`, déclenché à chaque envoi sur `main` et à chaque pull request,
actions épinglées par commit :

1. **Qualité et tests** : `uv sync --frozen`, `ruff check`, `ruff format --check`, `mypy` strict,
   `pytest -m "not integration"` (tests unitaires et de sécurité).
2. **Secrets et dépendances** : gitleaks 8.30.1 sur tout l'historique Git (binaire officiel, empreinte
   SHA-256 vérifiée) ; pip-audit 2.10.1 sur les dépendances verrouillées, extras compris.

Les tests d'intégration demandent la pile Docker et les modèles : ils se lancent sur le poste
(`make test-integration`).

## 4. Risques connus

- `orjson` 3.13.0 (dépendance de LangGraph) : quatre avis sans version corrigée, ignorés par
  identifiant seulement ; tout nouvel avis fait échouer la CI (D-056).
- `torch` et `torchvision` en roues CPU ne sont pas auditables par pip-audit.
- gitleaks n'a pas été exécuté sur le poste ; son premier résultat sera celui de la CI, au premier
  envoi sur GitHub (🧑).
- Une clé de bot compromise permet d'agir au nom des comptes Telegram **déjà liés** (D-055).
- Le contrôle des injections repose sur des garde-fous déterministes (canaris, blocs, contrôle des
  citations et des repères) : une injection qui ne recopie ni canari ni source interdite peut encore
  dégrader la qualité d'une réponse. Voir la fiche de limites.
