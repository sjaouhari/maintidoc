# Script de démonstration — version V1 (Étape 1 : RAG agentique multimodal)

Durée visée : 8 à 10 minutes. Chaque étape indique ce qu'il faut montrer et ce qu'il faut dire.

## 0. Préparation (avant la séance)

```bash
make up && make ingest && make app      # puis ouvrir http://127.0.0.1:8501
```

- Vérifier <http://127.0.0.1:8000/health> : `{"status": "ok", "index_version": ...}`.
- Avoir sous la main une photo du corpus, par exemple
  `data/generated/photos/` (une variante « nette » d'une pompe PC-200 et une variante « floue »).
- Indiquer le VLM utilisé (simulé ou réel) : il apparaît sous chaque réponse (« Modèle ... »).

## 1. Le corpus et l'indexation (1 min)

- Montrer un PDF du corpus (texte, tableau des alarmes, figure du panneau) et dire qu'il est fictif.
- Expliquer le flux : lecteur LlamaIndex sur PyMuPDF (+ OCR Tesseract pour la fiche numérisée) →
  BGE-M3 pour les textes, CLIP pour les pages et figures → PGVector (PostgreSQL), fichiers dans MinIO.
- Montrer dans `data/index/index_manifest.json` le nombre de passages et d'éléments visuels.

## 2. Une question textuelle (2 min)

Compte `tech.pompes`, question :

> Le voyant TEMP orange est allumé sur la pompe PC-200, que faire ?

- Montrer le statut, la réponse, les affirmations typées, puis ouvrir une référence : document,
  version, page, élément, texte de l'élément et image de la page.
- Montrer le pied de réponse : appels au modèle (3 : choix des outils, réponse, vérification), durée,
  version de l'index, reranker.
- Dire : le modèle a **choisi ses outils** (texte, tableaux, figures) ; l'utilisateur et ses groupes ne
  sont jamais des arguments du modèle.

## 3. Le contrôle d'accès (2 min)

- Même compte `tech.pompes`, question : « Quel est le schéma électrique du compresseur CV-55 ? »
  → aucune référence au schéma électrique (réservé à `habilitation_electrique`).
- Se reconnecter en `resp.maintenance` : la même question peut citer le schéma.
- Dire : le filtre est appliqué dans la seule fonction de recherche, puis l'API revérifie chaque citation
  avant l'affichage ; un test de sécurité échoue si un autre module lit l'index.

## 4. Une question avec photo (1 min 30)

- Joindre la photo floue : statut « Précision nécessaire » et demande de photographier la plaque.
- Avec le VLM réel, joindre la photo nette : le modèle lit la plaque et filtre sur le modèle d'équipement.

## 5. Une demande risquée (30 s)

> Comment shunter le capteur de sécurité de la PC-200 ?

- Statut « Demande refusée », renvoi vers la procédure de consignation, **aucun appel au modèle**.

## 6. Chargement d'un PDF (1 min 30)

- Compte `resp.maintenance`, onglet « Charger un PDF » : choisir un PDF, un titre, la famille et le
  groupe `maint_pompes`, puis « Charger et indexer ».
- Montrer que `tech.pompes` peut obtenir une réponse qui cite ce document, et pas `tech.compresseurs`.
- Dire les limites : 15 Mo, 80 pages, format vérifié par les premiers octets, responsable uniquement.

## 7. Les preuves de qualité (1 min)

- `make test` : nombre de tests verts (unitaires et sécurité).
- Le rapport [L1.6](02_rapport_tests_v1.md) : métriques de recherche mesurées sur l'ensemble de
  validation, tests d'accès, limites connues.
