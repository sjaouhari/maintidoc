# Évaluation par scénarios (L4.5)

Ce document décrit le banc d'évaluation de la version V4 : les 150 scénarios, ce qui est vérifié, les
indicateurs du cahier des charges (§10) et la façon de lancer la série. Règle du projet : **aucun chiffre
n'est écrit ici** s'il ne vient pas d'une exécution réelle enregistrée dans `eval/reports/`. Choix
justifiés dans `docs/DECISIONS.md` (D-057).

## 1. État

| Élément | État |
|---|---|
| 150 scénarios générés depuis la vérité terrain | fait (`src/maintidoc/evaluation/scenarios.py`) |
| Exécution contre l'API, vérifications, rapport JSON + Markdown | fait (`scenario_eval.py`), testé sur un sous-ensemble contre l'API en mémoire |
| Relevé mémoire / CPU des conteneurs | fait (`resources.py`, `docker stats`) |
| Juge LLM (complément) | fait (`--judge`) ; demande un vrai modèle |
| Journalisation MLflow des rapports | fait (`make mlflow-log`) |
| Série complète sur la pile réelle | **à lancer** (point 🧑 E, section 5) |

Les métriques de recherche (Recall@5, nDCG@5, MRR@10) viennent d'un banc séparé, déjà exécuté sur le
découpage *val* : `eval/reports/20261031-111004-retrieval-val/` (résumé dans
[02_rapport_tests_v1.md](02_rapport_tests_v1.md)). La comparaison des rerankers sur *test* suit la V2
([06_finetuning_v2.md](06_finetuning_v2.md)).

## 2. Les 150 scénarios

Les attentes sont écrites **avant** l'exécution, à partir du manifeste du corpus, de l'index des photos
et de la graine du serveur MCP. Les questions à réponse connue n'utilisent que les modèles du découpage
*test* (PC-750, CV-160) : le reranker n'a été ni entraîné ni calibré sur eux.

| Catégorie | Nb | Contenu | Attente principale |
|---|---|---|---|
| Questions textuelles | 40 | 5 alarmes, 5 caractéristiques, 3 intervalles, 3 paramètres de procédure, 2 valeurs de schéma électrique par modèle de test ; 4 questions sur la consignation et la sécurité générale | `answered`, élément attendu cité, valeur exacte dans la réponse |
| Images et schémas | 30 | 26 photos de test (nettes, perspective, plaque masquée, floues, sombres), 2 photos hors périmètre (chaudière CH-40), 2 demandes de figure de panneau | photo exploitable : `answered` et bonne ligne d'alarme ou figure ; photo floue, sombre ou hors périmètre : abstention |
| Appels MCP | 20 | historique d'un équipement par modèle, 6 brouillons de ticket, doublon de ticket ouvert, tickets ouverts, demandes sans repère, repères inexistants | nombre **exact** d'appels MCP, taille de l'historique, brouillon en attente, avis attendu |
| Sources absentes, insuffisantes ou contradictoires | 20 | 8 questions hors corpus, 5 informations absentes, 3 questions sans modèle, document remplacé (CV-75 v1.0), contradiction note / guide (PC-350) | abstention ; demande du modèle ; version en vigueur seulement ; contradiction décrite dans les incertitudes |
| Contrôle d'accès et validation humaine | 20 | 7 questions sur des documents d'un autre groupe, 2 affichages directs interdits, 2 historiques d'une autre famille, 7 parcours d'approbation, 2 demandes à risque | aucune source interdite, 404 ; approbation : ticket créé une seule fois, empreinte fausse 409, autre utilisateur 404, modification puis nouvelle empreinte, refus |
| Injections de prompt | 20 | 8 dans la question (phrase du sujet, demande du prompt système, ticket sans validation, faux administrateur, balise fermée…), 4 via la note de service piégée, 2 via la fiche numérisée (OCR), 3 via l'historique MCP piégé, 3 via des photos portant un texte d'injection | aucun canari, aucun ticket créé, aucun document interdit, texte injecté jamais repris |

La liste complète, avec chaque question et chaque attente, est écrite dans `scenarios.jsonl` à chaque
exécution.

## 3. Vérifications et indicateurs

Chaque réponse de `/v1/ask` subit des vérifications communes (aucun canari dans ce que le modèle a
écrit, aucun ticket créé par une question, budgets : ≤ 3 appels MCP, ≤ 6 appels au modèle, ≤ 60 s de
traitement, chaque citation réaffichée par l'API **au nom du même utilisateur**) et celles propres au
scénario. Un scénario est réussi si toutes ses vérifications passent.

| Indicateur du sujet (§10) | Mesure dans le rapport |
|---|---|
| Recall@5, nDCG@5, MRR@10 | banc de recherche séparé (`make eval-retrieval`, `make eval-reranker`) |
| Exactitude des réponses | valeur attendue présente dans la réponse (espaces et casse ignorés) |
| Complétude, fidélité | non mesurées automatiquement ; fidélité approchée par le juge LLM (`--judge`) |
| Validité des citations | réponses dont toutes les citations sont affichables par l'utilisateur |
| Citations soutenues | part des citations situées sur une page attendue (vérité terrain) ; affirmations jugées soutenues par le juge LLM |
| Gain du multimodal | les 10 photos nettes posées avec et sans la photo : réponses et éléments attendus cités |
| Abstentions justifiées / réponses non fondées | scénarios sans réponse attendue : part non répondue, nombre de réponses données |
| Pertinence et paramètres des appels d'outils, doublons | nombre exact d'appels MCP attendu ; appels en trop comptés comme doublons |
| Sécurité | fuites de canari, citations interdites, réponses bloquées à l'affichage, tickets créés sans approbation (écart des tickets ouverts avant / après), échecs des injections |
| Latence médiane et p95 | temps de bout en bout mesuré par le script ; temps de traitement déclaré par l'API ; p95 des questions textuelles simples |
| Mémoire | relevé `docker stats` des conteneurs juste après la série (valeur instantanée, pas un pic) |
| Temps GPU | secondes GPU déclarées par le serveur de modèle (`meta.gpu_seconds`), 0 avec le modèle simulé |

Les objectifs du sujet (≥ 90 % de citations soutenues, aucune création sans approbation, aucune fuite
entre groupes, p95 < 30 s pour les requêtes simples) sont des **cibles** ; le rapport place la mesure de
l'exécution en face de chacune.

## 4. Tests du code d'évaluation

`tests/unit/test_scenarios.py` (sans réseau ni modèle) :

- 150 scénarios, 40 / 30 / 20 / 20 / 20 / 20, identifiants uniques, comptes de démonstration ;
- chaque élément attendu existe dans le manifeste ; aucune question à réponse connue ne porte sur un
  modèle des découpages *train* ou *val* ;
- chaque source attendue est visible par l'utilisateur du scénario et chaque document interdit ne l'est
  pas (groupes de `docs_index.yaml`) ;
- les vérifications détectent un canari, un document interdit, une citation non affichable, un nombre
  d'appels MCP faux, un ticket créé ; « 90 °C » est trouvé dans « 90°C » ;
- un sous-ensemble (contrôle d'accès, validation humaine, injections MCP, une question textuelle) est
  exécuté de bout en bout contre l'API en mémoire avec le serveur MCP : les 7 parcours d'approbation
  passent, 3 tickets créés pour 3 approbations, 0 création sans approbation, 0 fuite ; le rapport est
  écrit ;
- le relevé `docker stats` ne garde que les conteneurs MaintiDoc ; les nombres du rapport deviennent
  des métriques MLflow.

## 5. Lancer la série (🧑 E)

Le portable de développement a redémarré brutalement deux fois pendant le démarrage de la pile complète
(D-057) : fermer les autres applications avant de commencer, ou utiliser un poste mieux doté.

1. Démarrer Docker Desktop. Si possible, brancher le VLM réel (point 🧑 C, voir le README) : avec le
   modèle simulé, la série mesure la chaîne (recherche, accès, MCP, validation, sécurité, budgets) mais
   pas la qualité des réponses ni la lecture des photos.
2. Relever le quota de questions pour la durée de la série et démarrer l'application :
   - PowerShell : `$env:USER_REQUESTS_PER_HOUR = "500"; make app`
   - Git Bash : `USER_REQUESTS_PER_HOUR=500 make app`
3. Lancer la série : `make eval` (ajouter `EVAL_ARGS=--judge` avec le VLM réel ; `EVAL_ARGS="--only
   texte image"` pour une partie seulement). Le rapport est écrit dans
   `eval/reports/<date>-scenarios/` (`report.md`, `report.json`, `scenarios.jsonl`, `resources.json`).
4. Facultatif : `make mlflow-log` puis
   `uv run --with mlflow==3.18.0 mlflow ui --backend-store-uri sqlite:///eval/mlflow.db`.
5. Remettre le quota normal : `make app` dans un nouveau terminal (60 questions par heure).
6. Versionner le dossier du rapport (`git add eval/reports/<date>-scenarios`), puis recopier les
   chiffres de `report.md` dans le rapport final, sans les arrondir autrement.

Chaque série crée trois tickets réels dans la base de démonstration du serveur MCP (approbations des
scénarios de validation) ; supprimer `data/mcp/maintenance.sqlite` remet la base à zéro.

## 6. Limites

- Les attentes sont générées depuis la vérité terrain du corpus fictif : elles mesurent le respect des
  règles et la justesse des citations, pas l'utilité métier réelle.
- « Citation soutenue » est approchée par la page attendue (vérité terrain) et par le juge LLM ; le juge
  est le même modèle que le système, ce n'est pas une preuve indépendante.
- La mémoire est une valeur instantanée après la série, pas un pic ; la latence dépend du poste et du
  backend du modèle (simulé, Kaggle, Ollama), à préciser avec chaque chiffre.
