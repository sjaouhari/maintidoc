# Note technique — RAG multimodal agentique (Activité, Partie I)

*MaintiDoc, version V1. Cette note décrit les modèles choisis, les outils, les limites et des exemples
de questions-réponses réellement exécutés. Les métriques mesurées sont dans le
[rapport de tests L1.6](02_rapport_tests_v1.md).*

## 1. Correspondance avec le travail demandé

| Travail demandé (Activité §2) | Réalisation dans MaintiDoc |
|---|---|
| 1. PDF technique de maintenance avec texte, images, tableaux | 38 PDF fictifs générés (manuels, guides de dépannage, plans de maintenance, schémas électriques, une fiche numérisée sans couche texte) ; tout PDF peut aussi être chargé depuis l'interface |
| 2. Extraction et indexation avec LlamaIndex, embeddings open source, PGVector | lecteur LlamaIndex sur mesure (`MaintiDocPDFReader`, PyMuPDF + OCR Tesseract) qui produit des `Document` et `ImageDocument` ; nœuds `TextNode` et `ImageNode` dans deux `VectorStoreIndex` sur `PGVectorStore` (tables `text_chunks` et `visual_elements`, index HNSW cosinus, index GIN sur les groupes d'accès) |
| 3. CLIP pour les images ; descriptions textuelles indexées | CLIP ViT-B/32 encode pages et figures ; l'encodeur texte multilingue de CLIP permet une recherche texte → image en français et la photo du technicien est comparée aux figures (image → image) ; chaque figure reçoit une description générée par le VLM, indexée avec sa légende (D-039, D-046) |
| 4. Pipeline RAG avec un LLM open source (Qwen via Ollama par exemple) | Qwen2.5-VL-7B-Instruct (Apache-2.0), servi sur une T4 de Kaggle ou par Ollama via l'API compatible OpenAI ; réponse JSON fondée sur les seuls passages retrouvés, avec citations |
| 5. Interface Streamlit : chargement du PDF, questions, réponses | interface en français : connexion, question + photo, réponse avec références et pages citées, chargement d'un PDF (responsable) |
| 6. RAG agentique avec LangChain : sélection d'outils, interrogation de l'index, contexte, génération | trois outils LangChain en lecture seule choisis par le modèle, exécutés par le `ToolNode` de LangGraph ; fusion RRF, reranker, contexte borné, génération puis vérification |

## 2. Modèles choisis

| Rôle | Modèle (révision figée dans `configs/settings.yaml`) | Pourquoi |
|---|---|---|
| Embeddings texte | `BAAI/bge-m3` (1024 dimensions, MIT) | multilingue, bon en français, fonctionne sur CPU |
| Embeddings image | `sentence-transformers/clip-ViT-B-32` (512 dimensions) | demandé par l'Activité ; léger (CPU) |
| Texte → image en français | `sentence-transformers/clip-ViT-B-32-multilingual-v1` (Apache-2.0) | même espace que CLIP image, comprend le français |
| Reranker | `BAAI/bge-reranker-v2-m3` (Apache-2.0) | reclasse les candidats ; sera adapté en V2 |
| LLM / VLM | `Qwen/Qwen2.5-VL-7B-Instruct` en 4 bits (Apache-2.0) ; repli `Qwen/Qwen3-VL-4B-Instruct` | open source, lit les photos et le texte, tient sur une T4 de 16 Go en 4 bits |
| OCR | Tesseract (`fra`) | pages numérisées sans couche texte |

`Qwen2.5-VL-3B-Instruct` est exclu : sa licence est réservée à la recherche (D-004). Sur le portable
(sans GPU), un VLM simulé produit des sorties déterministes conformes au schéma : il permet de tester tout
le pipeline mais ne juge pas la qualité des réponses.

## 3. Outils et orchestration

**Indexation.** `make ingest` lit chaque PDF avec le lecteur LlamaIndex : un élément par page,
paragraphe (regroupé par titre), tableau (en Markdown) et figure (découpée avec sa légende). Une page
avec moins de 50 caractères de texte passe par l'OCR. Les métadonnées de chaque nœud permettent de citer
et de filtrer : document, version, page, `element_id`, type, groupes d'accès, modèles d'équipement,
statut (en vigueur ou remplacé). L'ingestion est idempotente (empreinte de chaque PDF).

**Agent.** Pour chaque question :

1. lecture de l'intention par des règles (aucun appel au modèle) ; une demande à risque (« shunter un
   capteur ») est refusée tout de suite ;
2. avec une photo : analyse par le VLM (voyants, plaque signalétique) ;
3. le modèle choisit ses recherches (prompt versionné `tool_selection_v1`) parmi `search_documents`,
   `search_tables` et `search_figures` ; son choix, un JSON validé par Pydantic, devient des appels
   d'outils LangChain exécutés par le `ToolNode` de LangGraph ; second tour seulement si tout est vide ;
4. fusion des listes (Reciprocal Rank Fusion, k = 60), reranker, sélection de 6 passages et 2 images ;
5. réponse JSON (prompt `answer_v1`) qui distingue faits documentés, observations sur la photo et
   hypothèses ; vérification déterministe des citations puis contrôle des preuves par le modèle
   (`evidence_check_v1`) ; une seule nouvelle tentative, sinon `insufficient_evidence`.

**Gestion du contexte.** Les passages sont placés dans des blocs de données délimités : leur contenu
n'est jamais une instruction (une note de service et un post-it du corpus contiennent des injections).
Le bloc de documents est borné à 6 000 caractères, chaque élément à 1 500.

**Sécurité.** Les outils n'ont qu'un argument, la requête : l'utilisateur et ses groupes sont liés par le
code. Le filtre d'accès est appliqué dans une seule fonction de recherche (un test échoue si un autre
module lit l'index), puis l'API revérifie chaque citation avant l'affichage. Budget par question :
6 appels au modèle, 60 secondes.

## 4. Limites

- **Modèle simulé par défaut.** Sans serveur Kaggle ni Ollama, les réponses viennent du VLM simulé :
  elles reprennent le premier passage retrouvé. La qualité réelle des réponses ne peut être jugée
  qu'avec Qwen (point de contrôle C du plan).
- **Pas de GPU local.** Ollama sur le portable est trop lent pour un usage interactif (D-041) ; Kaggle
  impose des sessions limitées et un tunnel.
- **Descriptions de figures.** Elles ne sont générées qu'avec un VLM réel ; avec le VLM simulé, les
  figures sont indexées avec leur légende et leur texte OCR seulement.
- **Tableaux.** Extraits par PyMuPDF en Markdown : un tableau complexe (cellules fusionnées) peut perdre
  sa structure.
- **Corpus fictif.** 38 documents générés : les résultats ne disent rien de documents réels plus variés.
- **Mémoire.** BGE-M3, CLIP et le reranker occupent environ 5 Go ; sur un portable chargé, le reranker
  peut être désactivé (`RERANKER=none`).
- **Documents chargés.** Hors Docker, sans Tesseract, les pages numérisées d'un PDF chargé restent sans
  texte ; un changement de modèle d'embedding oblige à les charger de nouveau (D-045).

## 5. Exemples de questions et réponses

Les exemples ci-dessous sont des sorties réelles de l'application.

EXEMPLES_A_COMPLETER
