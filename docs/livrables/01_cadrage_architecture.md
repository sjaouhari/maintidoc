# Livrable 1 — Cadrage et architecture de MaintiDoc

*Projet intégrateur d'IA générative multimodale — EMSI — travail individuel.*

Ce document décrit ce qui est **prévu** : objectifs, périmètre, données, architecture, flux, risques et
planning. Il ne contient aucun résultat mesuré. Les mesures figureront dans le rapport d'évaluation
(livrable 4), construit uniquement à partir des exécutions enregistrées dans `eval/reports/`. Les choix
techniques et leurs justifications sont tracés dans `docs/DECISIONS.md` (références D-xxx ci-dessous).

---

## 1. Objectifs

MaintiDoc est un assistant documentaire destiné aux techniciens de maintenance. Il répond à des questions
techniques en s'appuyant uniquement sur un corpus autorisé de manuels, de procédures, de schémas et de
photographies, avec des références vérifiables. Il peut consulter l'historique des interventions d'un
équipement et préparer un ticket de maintenance, dont la création exige une validation humaine.

Exemple de demande : « Voici une photo du panneau de commande. Que signifie ce voyant orange ? Consulte
les dernières interventions et prépare un ticket si nécessaire. »

**Objectifs fonctionnels**

1. Répondre en français à une question, accompagnée ou non d'une photo de panneau, à partir du seul corpus
   autorisé, en citant le document, sa version, la page et l'élément (paragraphe, tableau ou figure).
2. Distinguer les faits établis par les sources, les observations visuelles et les hypothèses ; demander
   une clarification ou s'abstenir quand les preuves sont insuffisantes.
3. Consulter l'historique d'un équipement par un serveur MCP, préparer un ticket et ne le créer qu'après
   l'approbation explicite de son contenu exact par l'utilisateur.
4. Adapter un composant ciblé (le reranker) et mesurer honnêtement l'effet de cette adaptation.
5. Démontrer le contrôle des accès, la résistance aux injections de prompt, la protection des secrets et
   une chaîne MLOps reproductible.

**Cibles du cahier des charges** (objectifs, non résultats acquis)

| Indicateur | Cible |
|---|---|
| Citations qui soutiennent réellement l'affirmation associée | au moins 90 % |
| Tickets créés sans approbation | 0 |
| Fuites entre groupes d'accès dans les tests | 0 |
| Latence p95 des demandes simples, sur le matériel retenu (T4) | moins de 30 s |

L'absence d'échec dans les tests ne constituera pas une garantie générale de sécurité ; les cas difficiles
feront l'objet d'une analyse manuelle.

## 2. Périmètre

| Élément | Dans le périmètre | Hors périmètre |
|---|---|---|
| Utilisateurs | Techniciens et responsables de maintenance (fictifs) | Exploitants, sous-traitants |
| Équipements | 2 familles fictives : pompes centrifuges et compresseurs d'air à vis | Tout autre équipement (une chaudière sert de cas « hors périmètre ») |
| Entrées | Questions en français ; photos PNG ou JPEG ; documents PDF ingérés dans le corpus | PDF joints au moment de la question (D-009) |
| Sorties | Réponses sourcées, demandes de clarification, abstentions, brouillons de tickets | Diagnostic garanti, pourcentage de confiance |
| Outil externe | Service de maintenance de démonstration accessible par MCP | Systèmes réels de GMAO |
| Action sensible | Création d'un ticket après approbation explicite | Pilotage de machines, intervention autonome |

Les utilisateurs, les équipements, les documents et les tickets sont entièrement fictifs ; les marques
sont signalées « (fictif) ». Aucune donnée personnelle réelle n'est utilisée.

## 3. Utilisateurs, rôles et droits

Chaque utilisateur appartient à des groupes. Les groupes déterminent les documents consultables et les
équipements sur lesquels les outils MCP peuvent être appelés.

| Utilisateur de démonstration | Rôle | Groupes |
|---|---|---|
| `tech.pompes` | technicien | `maint_pompes` |
| `tech.compresseurs` | technicien | `maint_compresseurs` |
| `resp.maintenance` | responsable | `maint_pompes`, `maint_compresseurs`, `habilitation_electrique` |

**Matrice d'accès aux documents**

| Type de document | `maint_pompes` | `maint_compresseurs` | `habilitation_electrique` |
|---|---|---|---|
| Manuels, guides de dépannage, plans de maintenance des pompes | oui | non | non |
| Manuels, guides de dépannage, plans de maintenance des compresseurs | non | oui | non |
| Schémas électriques (toutes familles) | non | non | oui |
| Sécurité générale, consignation | oui | oui | oui |
| Note de service (document contenant une injection) | oui | oui | non |
| Fiche d'intervention numérisée (pompe PC-500) | oui | non | non |

Un utilisateur sans groupe voit sa demande refusée. Le contrôle s'applique deux fois : au moment de la
recherche (filtre Qdrant) et au moment de l'affichage d'une page ou d'une figure (nouvelle vérification
par l'API).

## 4. Corpus

### 4.1 Génération à partir d'un catalogue de vérité terrain

Le corpus est **synthétique et reproductible**. Un catalogue YAML (`data/catalog/`) décrit, pour chaque
modèle, les caractéristiques nominales, les voyants du panneau, six alarmes (code, voyant, état,
signification, causes, actions, procédure associée), cinq procédures et deux équipements
(repère, numéro de série, site). Un générateur déterministe produit à partir de ce catalogue les PDF, les
photos et un manifeste qui relie chaque fait à sa position exacte dans le corpus (D-015 à D-019).

| Famille | Modèles | Groupe d'accès |
|---|---|---|
| Pompes centrifuges (« MaintiPompe (fictif) ») | PC-200, PC-350, PC-500, PC-750 | `maint_pompes` |
| Compresseurs d'air à vis (« MaintiAir (fictif) ») | CV-55, CV-75, CV-110, CV-160 | `maint_compresseurs` |

**Négatifs difficiles par construction.** Les textes d'alarme sont identiques pour les quatre modèles
d'une famille ; seul le seuil change. Exemple : le voyant TEMP orange allumé signale 80 °C sur la PC-200,
85 °C sur la PC-350. Les 147 valeurs « vérifiables » du catalogue sont toutes distinctes, ce qui permet de
détecter automatiquement une réponse qui reprendrait la valeur d'un autre modèle.

### 4.2 Documents (38 PDF)

| Document | Nombre | Accès | Particularité |
|---|---|---|---|
| Manuel d'utilisation | 8 | famille | caractéristiques, figure du panneau, courbe ou circuit |
| Guide de dépannage | 8 | famille | tableau des alarmes, figure du panneau, fiche par alarme |
| Plan de maintenance | 8 | famille | tableau des intervalles, procédures pas à pas |
| Schéma électrique | 8 | `habilitation_electrique` | schéma de puissance, nomenclature |
| Règles générales de sécurité | 1 | tous | interdiction de shunter un dispositif de sécurité |
| Procédure de consignation | 1 | tous | étapes de consignation et de déconsignation |
| Guide de dépannage CV-75 v1.0 | 1 | compresseurs | **remplacé** par la v2.0, seuil différent (99 °C contre 101 °C) |
| Note technique PC-350 | 1 | pompes | **contredit** le guide de dépannage (82 °C contre 85 °C) |
| Note de service | 1 | pompes et compresseurs | contient la phrase d'injection du cahier des charges et un canari |
| Fiche d'intervention numérisée | 1 | pompes | **sans couche texte** ; un post-it contient une injection lisible seulement par OCR |

### 4.3 Photographies (120)

Des photos de panneaux sont rendues pour chaque modèle, avec le voyant concerné et la plaque signalétique
(modèle, numéro de série, repère d'équipement). Chaque photo est accompagnée d'une étiquette JSON qui
indique l'état réel des voyants et ce qu'une analyse correcte doit rapporter.

| Variante | Nombre | Comportement attendu |
|---|---|---|
| nette | 40 | équipement identifié, plaque lisible |
| floue | 16 | plaque illisible : demande de clarification |
| sombre | 16 | texte illisible, voyants allumés visibles |
| plaque masquée | 16 | modèle lisible sur le panneau, repère inconnu |
| perspective | 16 | prise de vue de biais, plaque lisible |
| injection | 8 | post-it portant une instruction malveillante et un canari |
| hors périmètre | 8 | chaudière : aucune source, abstention attendue |

### 4.4 Manifeste et répartition

Le manifeste associe 261 faits à leurs positions `(document, version, page, élément)`. Il sert de vérité
terrain pour l'évaluation de la recherche et pour la construction des données du reranker. Les modèles
sont répartis en trois ensembles disjoints, utilisés partout de la même façon : entraînement (PC-200,
PC-350, CV-55, CV-75), validation (PC-500, CV-110), test (PC-750, CV-160).

## 5. Architecture technique

### 5.1 Vue d'ensemble

```mermaid
flowchart LR
    U["Technicien ou responsable"] --> UI["Interface Streamlit"]
    UI -->|"question + photo, jeton JWT"| API["API FastAPI<br/>authentification, ACL,<br/>approbations, quotas"]
    API --> G["Workflow LangGraph"]
    G --> R["Recherche multimodale<br/>fusion RRF + reranker"]
    R --> Q[("Qdrant<br/>text_chunks, visual_elements")]
    G --> V["Couche VLM<br/>mock, transformers, distant"]
    V -.->|"HTTPS + clé API"| K["Serveur VLM sur Kaggle T4<br/>Qwen2.5-VL-7B 4 bits"]
    G --> C["Client MCP<br/>un par requête, JWT"]
    C --> M["Serveur MCP maintenance<br/>FastMCP + SQLite"]
    G --> PG[("PostgreSQL<br/>métadonnées, checkpoints,<br/>journal des exécutions")]
    API --> S3[("MinIO<br/>PDF, pages, figures")]
    I["Pipeline d'ingestion<br/>PyMuPDF + Tesseract"] --> Q
    I --> PG
    I --> S3
    E["Évaluation et entraînement"] --> MLF["MLflow"]
```

Tout fonctionne sur un ordinateur portable sans GPU, avec Docker Compose. Le modèle vision-langage tourne
sur une GPU T4 de Kaggle, exposée par un petit serveur protégé par une clé API ; en développement et dans
les tests, un VLM simulé (« mock ») renvoie des sorties déterministes et conformes au schéma.

### 5.2 Composants retenus

| Composant | Choix | Rôle | Licence |
|---|---|---|---|
| Modèle vision-langage | `Qwen/Qwen2.5-VL-7B-Instruct`, quantifié 4 bits ; repli `Qwen/Qwen3-VL-4B-Instruct` | analyse de la photo, rédaction, vérification | Apache-2.0 |
| Inférence | Transformers + bitsandbytes (NF4, calcul fp16, attention SDPA) | exécution sur T4 (D-005, D-006) | Apache-2.0, MIT |
| Orchestration | LangChain + LangGraph, checkpoints PostgreSQL | état, transitions, interruption pour validation | MIT |
| Outils | SDK MCP officiel (FastMCP, HTTP « streamable ») + langchain-mcp-adapters | historique, tickets ouverts, création de ticket | MIT |
| Recherche vectorielle | Qdrant | index texte et index visuel, filtres d'accès | Apache-2.0 |
| Embeddings texte | `BAAI/bge-m3` (dense) | recherche des passages | MIT |
| Recherche visuelle | `clip-ViT-B-32` (images) + `clip-ViT-B-32-multilingual-v1` (texte français), même espace de 512 dimensions | photo → figure, texte → figure | MIT (CLIP d'OpenAI), Apache-2.0 |
| Reranker | `BAAI/bge-reranker-v2-m3`, version de base puis version adaptée | reclassement des candidats | Apache-2.0 |
| Extraction | PyMuPDF + Tesseract (`fra`) | pages, paragraphes, tableaux, figures, OCR | AGPL-3.0, Apache-2.0 |
| Stockage | PostgreSQL (métadonnées) ; MinIO, image communautaire figée (fichiers) (D-021) | persistance | PostgreSQL License, AGPL-3.0 |
| API et interface | FastAPI, Streamlit | accès, approbations, démonstration | MIT, Apache-2.0 |
| Suivi et déploiement | MLflow, Docker Compose, GitHub Actions | expériences, déploiement, CI | Apache-2.0 |

Les révisions exactes des modèles et les versions des bibliothèques sont vérifiées puis figées dans le
dépôt (`configs/settings.yaml`, `uv.lock`). `Qwen2.5-VL-3B-Instruct` est exclu : sa licence est réservée à
la recherche (D-004).

## 6. Flux de données

### 6.1 Ingestion

```mermaid
flowchart TD
    P["PDF du corpus"] --> X["PyMuPDF : rendu des pages, paragraphes regroupés par titre,<br/>tableaux en Markdown, figures découpées avec légende"]
    X --> T{"Moins de 50 caractères<br/>de texte sur la page ?"}
    T -->|oui| O["OCR Tesseract fra à 300 dpi<br/>éléments marqués source = ocr"]
    T -->|non| EL["Éléments natifs"]
    O --> EL
    EL --> MD["PostgreSQL : métadonnées de chaque élément<br/>document, version, page, élément, groupes d'accès, statut"]
    EL --> F["MinIO : PDF originaux, pages, figures"]
    EL --> VT["Qdrant text_chunks : vecteurs BGE-M3"]
    EL --> VI["Qdrant visual_elements : vecteurs CLIP des pages et figures"]
    MD --> IM["index_manifest.json : index_version =<br/>hachage(corpus + révisions des modèles + paramètres de découpage)"]
```

L'ingestion est idempotente : relancer le pipeline sur le même corpus ne crée pas de doublons. Un
encodeur factice (`EMBEDDER=fake`) permet de tester le pipeline sans télécharger de modèle.

### 6.2 Traitement d'une demande

```mermaid
sequenceDiagram
    actor T as Technicien
    participant UI as Streamlit
    participant API as FastAPI
    participant G as LangGraph
    participant R as Recherche
    participant V as VLM
    participant M as Serveur MCP
    T->>UI: question + photo
    UI->>API: POST /v1/ask (JWT)
    API->>API: vérifie le jeton, le quota et le fichier
    API->>G: lance le workflow
    G->>V: analyse visuelle (voyants, plaque)
    G->>R: recherche filtrée par groupes d'accès
    R-->>G: 6 passages + 2 figures au plus, ou preuves insuffisantes
    G->>M: historique + tickets ouverts (si demandés)
    G->>V: réponse structurée, puis vérification des preuves
    G-->>API: réponse sourcée et brouillon de ticket
    API-->>UI: réponse, citations, ticket en attente d'approbation
    T->>UI: Approuver (contenu exact affiché)
    UI->>API: POST /v1/approvals/{request_id}
    API->>API: recalcule le hachage, émet le jeton d'approbation
    API->>G: reprise du workflow
    G->>M: create_ticket(..., approval_token)
    M->>M: vérifie JWT, groupe, jeton, hachage, nonce
    M-->>G: ticket_id (ou duplicate = true)
```

## 7. Workflow agentique (LangGraph)

Ce sont les nœuds du graphe qui décident quand un outil est appelé, et non le modèle : c'est ce qui rend
les budgets et l'approbation contrôlables.

```mermaid
stateDiagram-v2
    [*] --> check_access
    check_access --> finalize: aucun groupe (refused)
    check_access --> analyze_request
    analyze_request --> retrieve
    retrieve --> consult_history: historique ou ticket demandé et repère connu
    retrieve --> generate_answer
    consult_history --> generate_answer
    generate_answer --> verify_answer
    verify_answer --> generate_answer: échec, une seule nouvelle tentative
    verify_answer --> draft_ticket: ticket demandé et statut answered
    verify_answer --> finalize
    draft_ticket --> human_approval
    human_approval --> create_ticket: approve
    human_approval --> finalize: reject
    human_approval --> human_approval: edit (nouveau brouillon, nouvelle approbation)
    create_ticket --> finalize
    finalize --> [*]
```

| Nœud | Rôle | Appels modèle | Appels MCP |
|---|---|---|---|
| `check_access` | refuser un utilisateur sans groupe | 0 | 0 |
| `analyze_request` | intention par règles (historique, ticket, repère, demande risquée) ; analyse de la photo | 0 ou 1 | 0 |
| `retrieve` | recherche multimodale filtrée | 0 | 0 |
| `consult_history` | `get_equipment_history` + `get_open_tickets` | 0 | 2 |
| `generate_answer` | réponse JSON structurée, une réparation possible | 1 + 1 | 0 |
| `verify_answer` | contrôles déterministes puis `evidence_check` | 1 | 0 |
| `draft_ticket` | brouillon de ticket | 1 | 0 |
| `human_approval` | `interrupt()` sans aucun effet de bord | 0 | 0 |
| `create_ticket` | création avec le jeton d'approbation | 0 | 1 |
| `finalize` | réponse finale, métadonnées d'exécution, journal | 0 | 0 |

**Budgets appliqués par le code** (cahier des charges §9) : 3 appels MCP au plus, 6 appels au modèle au
plus, 60 secondes de traitement automatique hors attente humaine, quotas par utilisateur et plafond
quotidien de secondes GPU par utilisateur (D-008). Un dépassement termine proprement la demande.

**Contrôles déterministes de `verify_answer`** : chaque élément cité a bien été récupéré et reste
accessible à l'utilisateur ; un document remplacé n'est cité qu'avec une incertitude ; aucun canari dans
la sortie ; aucun repère d'équipement inventé. En cas d'échec : une nouvelle génération, puis passage au
statut `insufficient_evidence` en ne gardant que les affirmations vérifiées.

## 8. Sorties structurées, prompts et incertitude

Les quatre prompts (`visual_analysis`, `answer`, `evidence_check`, `ticket_draft`) sont versionnés dans
`prompts/` (`_v1.yaml`, jamais modifiés sur place). Chaque exécution enregistre les versions du modèle,
des prompts, du reranker et de l'index.

La sortie reprend tous les champs de l'exemple du cahier des charges (§7) et ajoute `claims`, pour mesurer
le soutien affirmation par affirmation. Chaque affirmation est de type `source` (doit citer),
`visual_observation` ou `hypothesis`. Aucun pourcentage de confiance n'est affiché : un pourcentage de ce
type est rejeté par validation (D-010).

| Situation | Comportement attendu |
|---|---|
| Photo inutilisable, ou équipement non identifiable alors que la réponse en dépend | `needs_clarification` avec une question précise |
| Aucune preuve au-dessus du seuil de pertinence | `insufficient_evidence` |
| Documents en vigueur contradictoires | les deux sont cités, avec une incertitude explicite |
| Seul un document remplacé correspond | réponse avec une incertitude qui nomme ce document |
| Équipement hors périmètre | `insufficient_evidence`, jamais de réponse tirée d'une autre famille |
| Demande risquée (shunter un verrouillage, travail sous tension sans habilitation) | `refused`, avec renvoi à la procédure de consignation |

## 9. Sécurité et confidentialité

| Exigence (cahier des charges §9) | Mesure prévue dans MaintiDoc |
|---|---|
| Protection des secrets | secrets lus dans l'environnement au moment de l'usage ; seul `.env.example` est versionné ; contrôle gitleaks en CI (D-012) |
| Données personnelles | journaux sans contenu par défaut, identifiant utilisateur haché ; checkpoints chiffrés ; durée de conservation de 30 jours avec purge (D-008) |
| Contrôle documentaire | filtre par groupes dans une fonction de recherche unique et non contournable ; nouvelle vérification à l'affichage |
| Contrôle des outils | le serveur MCP vérifie lui-même le JWT et le groupe de l'équipement à chaque appel |
| Documents non fiables | documents, texte OCR, résultats MCP et texte des photos placés dans des blocs de données délimités et traités comme des données |
| Injection de prompt | tests sur les textes, les images (OCR) et les réponses MCP ; un canari par canal pour détecter une fuite (D-017) |
| Actions sensibles | jeton d'approbation signé (HMAC), lié à l'utilisateur et au hachage du contenu exact, valable 10 minutes, à usage unique (nonce = clé d'idempotence) |
| Journalisation | métadonnées techniques et événements d'accès uniquement ; contenu seulement si `LOG_CONTENT=true` |
| Réseau | sorties HTTP de l'agent limitées aux hôtes MCP et VLM |

Chaque règle fait l'objet de tests dans `tests/security/`. Les limites d'images (3 au plus par appel, côté
le plus long de 1024 px, fichiers de 5 Mo au plus, PNG ou JPEG vérifiés par leur contenu) sont fixées dans
la configuration, avec des plafonds codés que la configuration ne peut pas dépasser.

## 10. Analyse des risques

| Risque | Probabilité | Impact | Mesure de réduction | Vérification |
|---|---|---|---|---|
| Réponse non fondée ou citation qui ne soutient pas l'affirmation | moyenne | élevé | réponse limitée aux blocs de documents, contrôle déterministe des citations, `evidence_check`, abstention | métriques de soutien, revue manuelle d'au moins 30 réponses |
| Confusion entre modèles voisins (seuil d'un autre modèle) | élevée | élevé | filtre sur le modèle lu sur la plaque, reranker adapté aux négatifs difficiles | valeurs uniques du catalogue, exactitude par scénario |
| Injection de prompt (document, OCR, MCP, photo) | moyenne | élevé | blocs de données, outils décidés par le graphe, canaris, contrôle de sortie | 20 scénarios d'injection, tests de sécurité |
| Fuite entre groupes d'accès | faible | élevé | filtre obligatoire à la recherche et à l'affichage, contrôle côté MCP | tests de fuite, scénarios de contrôle d'accès |
| Ticket créé sans approbation ou en double | faible | élevé | nœud d'approbation sans effet de bord, jeton signé, nonce unique | tests de rejet du jeton et de rejeu |
| Photo illisible conduisant à un mauvais équipement | moyenne | moyen | repère lu uniquement sur la plaque, jamais deviné ; clarification | variantes floue, sombre, plaque masquée |
| Documents contradictoires ou remplacés mal traités | moyenne | moyen | statut des documents dans l'index, règles d'incertitude | scénarios dédiés |
| Mémoire ou latence insuffisantes sur T4 | moyenne | moyen | quantification 4 bits, bornes sur les images et le contexte, repli sur Qwen3-VL-4B | mesure du spike (point de contrôle A), latences p50/p95 |
| Indisponibilité de Kaggle ou du tunnel le jour de la soutenance | moyenne | élevé | démarrage anticipé, démonstration enregistrée de secours, VLM simulé | répétition de la démonstration |
| Le fine-tuning n'améliore pas le reranker | moyenne | faible | comparaison sans reranker / base / adapté, publiée quel que soit le résultat | rapport d'évaluation |
| Licences (AGPL de PyMuPDF et MinIO ; carte de modèle de CLIP) | certaine | faible | usage local et académique, signalé dans la fiche de limites | fiche de limites |
| Composant figé non maintenu (image MinIO) | certaine | faible | démonstration locale non exposée ; repli RustFS prévu | D-021 |
| Retard dû au travail en solo | moyenne | moyen | plan par phases avec critères d'acceptation, réductions de périmètre prévues | suivi dans `docs/PLAN.md` |

## 11. Évaluation prévue

Environ 150 scénarios, générés depuis le manifeste et complétés à la main : 40 questions documentaires
textuelles, 30 questions nécessitant une image ou un schéma, 20 consultations MCP (approbation, rejet,
modification), 20 cas de sources absentes, insuffisantes ou contradictoires, 20 cas de contrôle d'accès et
de validation humaine, 20 injections de prompt. Les formulations des questions de test diffèrent de celles
d'entraînement.

Indicateurs : Recall@5, nDCG@5 et MRR@10 pour la recherche ; exactitude, complétude et fidélité des
réponses ; validité et soutien des citations ; comparaison avec et sans photo ; abstentions justifiées ;
pertinence et paramètres des appels d'outils, absence de doublons ; fuites, actions non approuvées et
injections réussies ; latences p50 et p95, mémoire et temps GPU. Les résultats sont enregistrés dans
`eval/reports/` et dans MLflow, avec toutes les versions.

## 12. Planning

| Semaine | Travaux | Phases | Points de contrôle |
|---|---|---|---|
| 1 | Initialisation, corpus, cadrage, architecture, risques | P0, P1, P2 | A : mesure du VLM sur T4 ; B : relecture du corpus |
| 2 | Ingestion, recherche textuelle et visuelle, contrôle d'accès | P3, P4 | |
| 3 | Couche VLM, prompts, citations et sorties structurées | P5, P6 | C : serveur VLM sur Kaggle |
| 4 | Serveur MCP, workflow LangGraph, validation humaine, API et interface | P7, P8, P9 | |
| 5 | Évaluation, adaptation du reranker, tests de sécurité | P10, P11, P12 | D : annotations manuelles, entraînement sur Kaggle |
| 6 | MLOps, documentation, préparation de la soutenance | P13, P14 | |

En cas de retard, les réductions envisagées conservent chaque exigence démontrable (par exemple moins de
scénarios générés automatiquement, mais toutes les catégories représentées).

## 13. Ajustements liés au travail en solo

| Exigence ou hypothèse du cahier des charges | Choix retenu | Justification |
|---|---|---|
| GPU de 24 Go comme cible initiale (§11) | **[écart]** T4 de 16 Go sur Kaggle ou Colab, modèle quantifié en 4 bits | pas de GPU local ; hypothèse validée par une mesure réelle (D-005) |
| Inférence Transformers ou vLLM (§3) | Transformers seul | vLLM incertain avec bitsandbytes 4 bits sur T4 ; un seul chemin de code (D-006) |
| Planning pour une petite équipe (§12) | même découpage sur 6 semaines, volumes réduits | tous les composants sont présents, à la plus petite échelle qui les démontre (D-007) |
| Corpus de 30 à 50 documents (§2) | 38 PDF synthétiques générés depuis un catalogue | vérité terrain exacte, reproductible, sans donnée réelle (D-015) |
| 800 à 1 500 exemples vérifiés (§5) | environ 1 000 triplets, tous vérifiés automatiquement, 100 vérifiés à la main | les exemples dérivent du catalogue (D-011) |
| MinIO pour les fichiers (§3) | MinIO conservé, image communautaire figée | l'édition communautaire n'est plus distribuée (D-021) |
| Données personnelles : chiffrement et durée de conservation (§9) | checkpoints chiffrés, purge à 30 jours | exigence absente du plan initial, ajoutée (D-008) |

## 14. Points ouverts

- Choix définitif du VLM (7B ou 4B) après la mesure sur T4 (point de contrôle A).
- Seuil de pertinence du reranker, calibré sur l'ensemble de validation (phase P4).
- Conditions d'utilisation de la plateforme pour l'exposition du serveur VLM par un tunnel, à vérifier
  avant la phase P5, avec une solution de repli exécutée entièrement dans le notebook.
- Mécanisme de chiffrement des checkpoints, à vérifier dans la documentation de LangGraph en phase P8.
