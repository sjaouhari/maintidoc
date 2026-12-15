# Version V2 — Multimodalité et fine-tuning du reranker (L2.1 à L2.6)

Ce document décrit ce que la version V2 apporte, comment le reranker est adapté et comparé, et ce qui
reste à exécuter sur GPU. Les choix sont justifiés dans `docs/DECISIONS.md` (D-039, D-046, D-052 à
D-054). Règle du projet : aucun chiffre n'est écrit ici s'il ne vient pas d'une exécution réelle
enregistrée dans `eval/reports/`.

## 1. État des livrables

| Réf. | Livrable | État |
|---|---|---|
| L2.1 | Module d'analyse d'images avec VLM | code et tests faits (P5, V1) ; démonstration avec le VLM réel à faire sur Kaggle ou Ollama (🧑) |
| L2.2 | Pipeline RAG multimodal | fait en V1 : texte BGE-M3 + figures et pages CLIP + photo CLIP image → image, fusion RRF, reranker |
| L2.3 | Jeu de données d'adaptation | fait : 886 triplets d'entraînement, vérification automatique, échantillon de 100 à relire (🧑) |
| L2.4 | Reranker adapté et versionné | script et notebook Kaggle prêts, chemin vérifié sur CPU ; entraînement réel à lancer (🧑) |
| L2.5 | Rapport comparatif des métriques | procédure prête (`make eval-reranker`) ; résultats après L2.4 |
| L2.6 | Application V2 texte + photographie | faite : question + photo dans le web et le bot, précision demandée si la photo est ambiguë |

## 2. Analyse d'images et RAG multimodal (L2.1, L2.2, L2.6)

- **Analyse de la photo** (`agent/vision.py`, prompt `visual_analysis_v1`) : le VLM renvoie un JSON
  validé par Pydantic (`VisualAnalysis`) : qualité de l'image, équipement identifié ou non, modèle lu
  sur la plaque, voyants (libellé, couleur, état). Une réparation de JSON au plus, comptée dans le budget.
- **Limites** : 5 Mo, PNG ou JPEG vérifiés par les premiers octets, côté le plus long réduit à 1 024 px,
  nombre de pixels borné, 3 images au plus par appel.
- **Recherche multimodale** : la photo est comparée aux figures et pages du corpus (CLIP image → image),
  en plus des recherches texte et figures choisies par le modèle ; fusion RRF puis reranker.
- **Ambiguïté** : photo illisible, plaque non lue ou équipement non identifiable → statut
  `needs_clarification` et une question précise (« Pouvez-vous photographier la plaque
  signalétique ? »). Une ressemblance visuelle ne suffit jamais à affirmer un diagnostic.
- **Descriptions de figures** générées par le VLM et indexées (D-039, D-046) : seulement avec un VLM réel.

Avec le VLM simulé (poste sans GPU), l'analyse de photo ne lit rien : toute photo mène à une demande de
précision. C'est le comportement attendu du chemin « photo ambiguë » ; le chemin « plaque lisible »
demande le VLM réel.

## 3. Le jeu de données d'adaptation (L2.3)

Commande : `make corpus` puis `make reranker-data` → `data/generated/reranker/{train,val,test}.jsonl`,
`stats.json`, et `training/reranker/verification_log.csv`.

- **Un triplet** = une question, un passage pertinent (élément or : paragraphe, tableau ou légende de
  figure, précédé du titre du document) et un passage négatif difficile.
- **Questions** : les requêtes de recherche de chaque ensemble, avec une formulation propre à chaque
  ensemble (celle de test n'est jamais celle d'entraînement ; un test le vérifie, noms de modèles masqués).
- **Séparation par modèle d'équipement** (donc par document) : train PC-200, PC-350, CV-55, CV-75 ;
  val PC-500, CV-110 ; test PC-750, CV-160. Un test vérifie que chaque passage reste dans son ensemble.
- **Quatre sources de négatifs difficiles** (deux par question, les plus proches d'abord) :

| Source | Négatif | Ce qu'il apprend |
|---|---|---|
| `same_document` | autre élément du document or (autre page) | viser le bon paragraphe |
| `same_model` | autre document du même modèle, y compris une version remplacée | viser le bon document |
| `other_model` | le même fait pour un autre modèle : même texte, autre valeur | l'exemple du cahier des charges : alarme de température d'un autre équipement |
| `lexical` | le passage restant le plus proche par les mots | ne pas se fier aux mots communs |

- **Vérification automatique de chaque triplet** : le négatif n'est pas un élément or, n'est pas sur une
  page or, ne contient jamais la valeur attendue (41 candidats rejetés pour cette raison), et vient d'un
  document du même ensemble.
- **Volumes** (corpus `ffab0d4b8f41553e`, `stats.json`) :

| Ensemble | Questions | Triplets | same_document | same_model | other_model | lexical |
|---|---|---|---|---|---|---|
| train | 122 | 886 | 228 | 244 | 170 | 244 |
| val | 61 | 464 | 114 | 122 | 106 | 122 |
| test | 61 | 462 | 114 | 122 | 104 | 122 |

- **Relecture humaine** : 100 triplets tirés au hasard, stratifiés par ensemble et par source, sont dans
  `training/reranker/verification_log.csv`. Colonnes `verdict` (`ok` / `ko`) et `comment` à remplir à la
  main (🧑). Un `ko` doit être expliqué ; si plus de quelques triplets sont `ko`, la règle de
  construction est corrigée et le jeu régénéré.

## 4. L'entraînement sur Kaggle (L2.4)

Script : `training/reranker/train_reranker.py`, recopié dans `notebooks/kaggle_reranker_training.ipynb`.

- Modèle de départ `BAAI/bge-reranker-v2-m3`, révision figée `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`
  (Apache-2.0).
- Paires d'entraînement : chaque négatif une fois (étiquette 0), chaque passage or distinct une fois
  (étiquette 1) : 1 068 paires. Perte d'entropie croisée binaire.
- GPU T4 : fp16 (jamais bf16), attention SDPA, gradient checkpointing, lots de 8 × 2 étapes
  d'accumulation, taux d'apprentissage 2e-5, 4 époques au plus, graine 1234.
- Arrêt anticipé sur le nDCG@5 de validation (chaque question de val reclasse ses passages or et ses
  négatifs), meilleure époque gardée.
- Traces : MLflow (paramètres, nDCG@5 de val par époque, métriques finales) dans `mlflow.db`, et
  `results.json` (révision de départ, empreintes SHA-256 des données, empreinte des poids).
- Versionnement du modèle adapté : dossier `models/reranker-finetuned/` (non versionné dans Git, comme
  tous les poids) ; sa « révision » dans `configs/settings.yaml` est le début de l'empreinte SHA-256 des
  poids, contrôlée à chaque chargement.

Vérification faite : le script a tourné de bout en bout sur le CPU du portable avec un modèle minuscule
(`cross-encoder/ms-marco-TinyBERT-L2-v2`), pour s'assurer que la session Kaggle ne sera pas perdue.
Ces chiffres ne sont pas des résultats et ne sont pas rapportés.

### Procédure (🧑, environ 30 minutes dont l'attente)

1. `make corpus` puis `make reranker-data` (sur le portable).
2. Kaggle → *Datasets* → *New dataset* : déposer `train.jsonl`, `val.jsonl`, `test.jsonl` et
   `stats.json` de `data/generated/reranker/` (jeu privé, données fictives).
3. Importer `notebooks/kaggle_reranker_training.ipynb` dans Kaggle, *Add input* → ce jeu de données,
   *Accelerator* = GPU T4, *Internet* = On, puis *Run all*.
4. Télécharger `maintidoc-reranker.zip` (panneau *Output*), le décompresser dans `models/` : le dossier
   `models/reranker-finetuned/` doit contenir `model.safetensors`.
5. Copier `results.json` et `mlflow.db` dans `eval/reports/<date>-reranker-training/`.
6. Dans `configs/settings.yaml`, remplacer `reranker_finetuned: null` par :

   ```yaml
   reranker_finetuned:
     id: models/reranker-finetuned
     revision: <les 12 premiers caractères de weights_sha256 dans results.json>
     license: Apache-2.0
   ```

## 5. La comparaison (L2.5)

1. `make up`, puis `make eval-reranker` : recherche complète sur l'ensemble **test** (modèles jamais vus
   à l'entraînement), trois configurations (sans reranker, reranker d'origine, reranker adapté), avec et
   sans filtre de modèle, Recall@5, nDCG@5, MRR@10. Rapport dans `eval/reports/<date>-retrieval-test/`.
2. Calibrer le seuil du reranker adapté sur val :
   `make eval-retrieval RETRIEVAL_ARGS="--split val --rerankers finetuned"`, puis reporter le seuil
   suggéré dans `retrieval.rerank_thresholds.finetuned`.
3. Qualité des réponses finales : relancer l'évaluation des scénarios (`make eval`, livrable L4.5) avec
   l'API démarrée en `RERANKER=finetuned`, et comparer au rapport obtenu avec `RERANKER=base`.

Le rapport donnera les valeurs observées, y compris si l'adaptation n'améliore rien : sur ce corpus, le
reranker d'origine place déjà le bon passage en premier dans presque tous les cas sur val
(MRR@10 = 0,98 sans filtre de modèle, rapport `20261031-111004-retrieval-val`), la marge de progrès
porte surtout sur le nDCG@5 (0,64 sans filtre, 0,73 avec).

## 6. Tests

| Exigence | Test |
|---|---|
| 800 à 1 500 triplets, quatre sources | `test_train_has_the_expected_size_and_all_four_sources` |
| Le négatif ne contient jamais la valeur attendue | `test_negatives_never_contain_the_expected_value` |
| Pas de fuite entre ensembles | `test_every_passage_stays_in_its_split`, `test_questions_are_worded_differently_in_each_split` |
| Échantillon de vérification stratifié, déterministe | `test_the_verification_log_holds_100_stratified_rows_to_check`, `test_the_sample_is_deterministic` |
| Le notebook contient le script actuel et épingle ses bibliothèques | `test_the_notebook_embeds_the_current_script_and_pins_its_libraries` |
| Poids adaptés conformes à l'empreinte figée | `test_the_fine_tuned_weights_must_match_the_pinned_digest` |
| Seuil propre à chaque reranker | `test_each_reranker_gets_its_own_calibrated_threshold`, `test_high_threshold_means_insufficient_evidence` |
| Photo ambiguë → précision | `test_ask_with_a_photo`, `test_a_photo_without_readable_nameplate_asks_for_clarification` |
