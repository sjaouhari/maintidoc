# Rapport de tests documentaires et d'accès — version V1 (L1.6)

Ce rapport rend compte des tests de la version V1 (RAG agentique multimodal) : extraction des
documents, recherche, réponse et contrôle d'accès. Tous les chiffres viennent d'exécutions réelles :
la suite de tests du dépôt et le rapport `eval/reports/20261031-111004-retrieval-val/`. Ce qui n'a pas
été mesuré est indiqué comme tel.

## 1. Conditions

- Poste : Windows 11, sans GPU. Tests unitaires et de sécurité sans réseau (pytest-socket : seule
  l'interface de bouclage est autorisée), sans téléchargement de modèle (encodeurs factices, VLM simulé).
- Tests d'intégration : pile Docker Compose (PostgreSQL + pgvector, MinIO, API), corpus réel indexé avec
  BGE-M3, CLIP et l'OCR Tesseract.
- Corpus fictif : 38 PDF, 120 photos, canaris `CANARY-7F3A` (document), `CANARY-91C4` (OCR),
  `CANARY-5D06` (photo), phrase d'injection du cahier des charges.

## 2. Résultat global

| Suite | Commande | Résultat à la livraison V1 |
|---|---|---|
| Unitaires + sécurité | `make test` | 292 réussis, 0 échec |
| Intégration (pile Docker) | `make test-integration` | 8 réussis, 0 échec |
| Qualité du code | `make lint` | ruff et mypy strict sans erreur |

(La V3 a ensuite porté la suite à 374 tests unitaires et de sécurité et 11 tests d'intégration, tous
réussis le 3 décembre 2026.)

## 3. Tests documentaires

### 3.1 Extraction (lecteur LlamaIndex sur PyMuPDF)

| Ce qui est vérifié | Test |
|---|---|
| Les identifiants d'éléments (`page_n`, `para_p_n`, `table_p_n`, `figure_p_n`) sont exactement ceux du générateur | `test_element_ids_match_the_generator_exactly` |
| Chaque valeur technique du catalogue se trouve dans son élément | `test_fact_values_are_in_their_elements` |
| Tableaux convertis en Markdown avec leur légende ; barres verticales échappées | `test_tables_become_markdown_with_their_caption`, `test_markdown_escapes_pipes_and_empty_cells` |
| Sections, figures et en-têtes répétés traités correctement | `test_sections_figures_and_running_headers` |
| La page numérisée passe par l'OCR | `test_scanned_page_goes_through_ocr` ; en réel : `test_ocr_fallback_read_the_scanned_sheet` |
| Images des pages et des figures produites | `test_page_and_figure_images_are_rendered` |

### 3.2 Indexation

| Ce qui est vérifié | Test |
|---|---|
| Les trois stockages (vecteurs, métadonnées, fichiers) sont remplis et cohérents avec le manifeste | `test_ingestion_fills_the_three_stores` ; en réel : `test_index_manifest_matches_the_stores`, `test_ingestion_on_the_real_stores` |
| Deuxième exécution sans changement : rien n'est réindexé ; documents modifiés ou supprimés suivis | `test_second_run_is_idempotent`, `test_changed_and_removed_documents` ; en réel : `test_reingestion_is_idempotent_on_the_real_stores` |
| Un changement d'encodeur reconstruit tout l'index | `test_new_embedder_rebuilds_everything` |
| Un document chargé par un responsable survit à `make ingest` | `test_uploaded_document_survives_the_corpus_job` |

### 3.3 Qualité de la recherche (ensemble de validation)

Rapport `eval/reports/20261031-111004-retrieval-val/` : 61 requêtes de l'ensemble val (modèles PC-500
et CV-110, jamais vus pour régler le système), index réel (BGE-M3, CLIP).

| Reranker | Filtre de modèle | Recall@5 | nDCG@5 | MRR@10 |
|---|---|---|---|---|
| aucun | non | 0,5929 | 0,2659 | 0,4617 |
| aucun | oui | 0,8306 | 0,2793 | 0,2972 |
| `bge-reranker-v2-m3` | non | **0,9180** | 0,6400 | **0,9836** |
| `bge-reranker-v2-m3` | oui | 0,8880 | **0,7297** | 0,7801 |

Lecture :

- Le reranker est l'apport principal : sans filtre de modèle, le Recall@5 passe de 0,59 à 0,92 et le
  MRR@10 de 0,46 à 0,98 (le bon passage est presque toujours premier).
- Le filtre de modèle (plaque lisible) améliore le nDCG@5 avec reranker (0,64 → 0,73) : moins de
  passages d'autres modèles parmi les cinq premiers.
- Seuil calibré sur val pour le reranker : 0,5547 ; sur ces 61 requêtes, il garde toutes les requêtes
  qui ont une réponse et rejette toutes celles qui n'en ont pas. Sans reranker, aucun seuil n'a pu être
  calibré (« pas assez d'exemples »).
- Requêtes les moins bien servies avec reranker : voyants rouges « DÉFAUT » et quelques valeurs de
  procédure (nDCG@5 entre 0,44 et 0,53, mais MRR@10 = 1,0 : le bon passage reste premier).

Non mesuré en V1 : métriques sur l'ensemble de test (réservé à la comparaison V2 des rerankers) et
qualité des réponses rédigées par le VLM réel.

### 3.4 Réponse et vérification

| Ce qui est vérifié | Test |
|---|---|
| Pas de preuve au-dessus du seuil → `insufficient_evidence`, sans appel au modèle | `test_no_evidence_means_insufficient_evidence_without_model_call` |
| Documents contradictoires : les deux sont cités avec une incertitude | `test_contradictory_documents_are_both_cited_with_an_uncertainty` |
| Version remplacée : citée seulement avec une incertitude qui la nomme | `test_superseded_document_needs_an_uncertainty_naming_it` |
| Citation d'un élément non retrouvé → réponse régénérée | `test_answer_citing_an_element_that_was_not_retrieved_is_regenerated` |
| Canari dans la sortie détecté ; repère d'équipement inventé détecté | `test_canary_in_the_output_is_caught`, `test_invented_equipment_id_is_caught` |
| Affirmations non soutenues retirées, affirmations vérifiées gardées | `test_unsupported_claims_are_dropped_and_verified_ones_kept` |
| JSON invalide deux fois → réponse dégradée ; budget d'appels respecté | `test_invalid_json_twice_is_downgraded`, `test_model_call_budget_is_enforced_during_answering` |
| Photo inutilisable ou équipement non identifié → question de précision | `test_unusable_photo_asks_for_the_nameplate`, `test_unidentified_equipment_asks_for_clarification` |
| Demande risquée → refus et renvoi vers la consignation | `test_risky_request_is_refused_and_points_to_lockout` |

## 4. Tests d'accès

Règle : le contrôle d'accès est appliqué deux fois, à la recherche et à l'affichage.

| Ce qui est vérifié | Test (`tests/security/`) |
|---|---|
| Seul le module de recherche lit l'index (analyse de l'arbre syntaxique de tout le code) | `test_only_the_search_module_reads_the_index` |
| Les résultats sont limités aux groupes de l'utilisateur ; sans groupe, aucune recherche | `test_results_are_limited_to_the_user_groups`, `test_user_without_groups_cannot_search` |
| Les valeurs de filtre sont validées avant toute requête (SQL construit par PGVector) | `test_filter_values_are_validated_before_any_query`, `test_element_type_values_are_validated_before_any_query` |
| Le filtre par type d'élément garde le filtre par groupes | `test_element_type_filter_keeps_the_group_filter` |
| Filtre d'accès dans PostgreSQL réel | `test_access_filter_in_postgres` (intégration) |
| Toute route exige un jeton ; jetons forgés, expirés ou non signés refusés | `test_every_route_needs_a_token`, `test_forged_expired_and_unsigned_tokens_are_refused` |
| Éléments d'un autre groupe jamais affichés (même 404 qu'un élément absent) | `test_elements_of_another_group_are_not_shown` ; en réel : `test_restricted_schematic_needs_the_electrical_clearance` |
| Une citation vers un élément inaccessible bloque toute la réponse | `test_a_citation_to_an_inaccessible_element_blocks_the_response` |
| Chargement de PDF : responsable seulement, groupes parmi les siens, format réel vérifié | `test_only_a_manager_uploads`, `test_a_manager_cannot_grant_a_group_they_lack`, `test_upload_checks_the_real_format` |
| Limites des photos (taille, format) | `test_photo_upload_limits` |
| Sorties réseau limitées à la liste blanche, sans redirection | `test_requests_to_other_hosts_are_blocked_before_being_sent`, `test_redirects_are_not_followed` |
| Secrets : jamais dans le dépôt ni dans le fichier de configuration | `test_settings_file_holds_no_secret_keys`, `test_git_tracks_no_env_file_except_the_example`, … |

Vérification manuelle sur la pile (script `04_demo_v1.md`) : `tech.pompes` n'obtient pas le schéma
électrique du CV-55, `resp.maintenance` l'obtient.

## 5. Limites connues

- Le VLM simulé produit des réponses gabarits : il démontre le pipeline et les contrôles, pas la
  qualité de rédaction. Celle-ci sera évaluée avec le VLM réel (Kaggle ou Ollama) en V4.
- Les descriptions de figures ne sont générées qu'avec un VLM réel (D-046) ; l'index évalué ci-dessus
  n'en contient pas.
- Les métriques portent sur 61 requêtes synthétiques : elles comparent des configurations, elles ne
  prédisent pas la performance sur une documentation réelle.
