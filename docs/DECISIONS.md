# Journal des décisions — MaintiDoc

Chaque entrée : **contexte**, **décision**, **conséquence**. Les écarts par rapport au cahier des charges
(`docs/brief.pdf`) sont marqués **[écart]** pour pouvoir les justifier dans le rapport. Les simples
interprétations d'un point ambigu du cahier des charges sont marquées **[interprétation]**.

---

## D-001 — Emplacement du cahier des charges (P0, 2026-10-21)

- **Contexte.** Le dossier du projet était vide. Le cahier des charges se trouvait dans les
  Téléchargements sous deux noms (`Projet IA Générative Multi Modale V2.pdf` et `… V2 (1).pdf`), avec la
  même empreinte SHA-256 (`e88ac22e…cebcd`).
- **Décision.** Copie dans `docs/brief.pdf`. Le fichier est exclu de Git (`.gitignore`) : c'est un document
  de l'enseignant, il n'a pas à être redistribué si le dépôt devient public.
- **Conséquence.** Un clone neuf ne contient pas le cahier des charges ; le README l'indique.

## D-002 — Python 3.11 géré par uv, dépendances figées (P0)

- **Contexte.** Le poste a Python 3.13 ; la pile impose 3.11. Le cahier des charges (§3) exige des versions
  vérifiées puis figées.
- **Décision.** `uv` installe et gère Python 3.11 (`requires-python = "==3.11.*"`). Chaque dépendance est
  figée avec `==` après vérification sur PyPI à la date d'ajout, et `uv.lock` est versionné. Les
  dépendances sont ajoutées **phase par phase**, au moment où leur API est vérifiée dans la documentation
  officielle, plutôt que toutes au démarrage.
- **Conséquence.** Installation reproductible ; `pyproject.toml` grossit au fil des phases.

## D-003 — Environnement Windows : GNU make via winget, recettes neutres (P0)

- **Contexte.** Le poste est sous Windows 11 sans `make` ; le Makefile est demandé.
- **Décision.** Installation de GNU make 4.4.1 (`winget install ezwinports.make`, installation
  utilisateur, réversible). Les recettes du Makefile n'appellent que `uv` et `docker` et n'utilisent pas
  de syntaxe propre à un shell, pour fonctionner sous `cmd`, PowerShell/Git Bash et Linux (CI).
- **Conséquence.** Les mêmes commandes `make …` fonctionnent sur le poste, dans la CI et sur un clone neuf.

## D-004 — Modèles retenus, licences et révisions figées (P0)

- **Contexte.** Le cahier des charges (§3) demande de vérifier licences et versions. Vérification faite sur
  l'API Hugging Face le 2026-10-21.
- **Décision.**

  | Rôle | Modèle | Licence vérifiée | Révision figée |
  |---|---|---|---|
  | Embeddings texte | `BAAI/bge-m3` | MIT | `5617a9f61b028005a4858fdac845db406aefb181` |
  | Reranker de base | `BAAI/bge-reranker-v2-m3` | Apache-2.0 | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` |
  | CLIP images | `sentence-transformers/clip-ViT-B-32` | aucune balise sur HF ; CLIP d'OpenAI sous MIT (dépôt `openai/CLIP`) | `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f` |
  | CLIP texte (FR) | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | Apache-2.0 | `58edf8cada9e398793dca955574a48cbb7f18be2` |
  | VLM | `Qwen/Qwen2.5-VL-7B-Instruct` | Apache-2.0 | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
  | VLM de repli | `Qwen/Qwen3-VL-4B-Instruct` | Apache-2.0 | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |

  `Qwen/Qwen2.5-VL-3B-Instruct` est **exclu** : sa licence est `qwen-research` (usage de recherche
  uniquement), vérifié sur Hugging Face.
- **Conséquence.** Les révisions sont dans `configs/settings.yaml` et remontent dans `RunMeta`. La carte de
  modèle de CLIP (OpenAI) place tout déploiement hors périmètre : acceptable pour un prototype académique,
  à mentionner dans la fiche de limites (P14).

## D-005 — [écart] GPU cible : T4 16 Go au lieu de 24 Go (P0)

- **Contexte.** Le cahier des charges (§11) pose « un GPU de 24 Go » comme cible initiale plausible, « à
  valider par benchmark ». Je n'ai pas de GPU ; je dispose de Kaggle/Colab avec une T4 de 16 Go
  (architecture Turing : pas de bf16, pas de FlashAttention 2).
- **Décision.** Qwen2.5-VL-7B quantifié en 4 bits NF4 (bitsandbytes), calcul en fp16, attention SDPA, une
  seule T4 (`device_map={"": 0}`), images bornées (`max_pixels`). Le notebook
  `notebooks/kaggle_vlm_spike.ipynb` mesure temps de chargement, latence et mémoire GPU de pointe : c'est
  le « benchmark » demandé. Si la 7B ne tient pas ou est trop lente, repli sur Qwen3-VL-4B (Apache-2.0).
- **Conséquence.** Latences mesurées sur T4, rapportées telles quelles. Résultats du spike : *en attente
  (point de contrôle A)*.

## D-006 — Inférence avec Transformers, pas vLLM (P0)

- **Contexte.** Le cahier des charges (§3) propose Transformers, et vLLM « si la configuration retenue est
  prise en charge ».
- **Décision.** Transformers 5.x (API vérifiée : `Qwen2_5_VLForConditionalGeneration`,
  `processor.apply_chat_template(..., tokenize=True, return_dict=True)`, paramètre `dtype`,
  `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")`). La combinaison
  T4 + quantification 4 bits bitsandbytes + modèle vision-langage n'est pas une configuration sûre pour
  vLLM, et l'usage est d'une requête à la fois.
- **Conséquence.** Débit plus faible qu'avec vLLM, mais un seul chemin de code, plus simple à expliquer.

## D-007 — Taille du projet adaptée au travail en solo (P0)

- **Contexte.** Le planning du cahier des charges (§12) vise « une petite équipe » ; je suis seul, sur environ
  6 semaines, sans GPU local.
- **Décision.** Tous les composants exigés sont présents, chacun à la plus petite échelle qui le démontre :
  corpus synthétique de 38 PDF (fourchette 30–50 du cahier des charges), 2 familles × 4 modèles,
  ~1 000 triplets pour le reranker (fourchette 800–1 500), ~150 scénarios d'évaluation. Rien n'est ajouté
  hors cahier des charges.
- **Conséquence.** Démonstration complète mais volumes modestes ; les limites sont documentées.

## D-008 — Exigences du cahier des charges absentes du plan initial, ajoutées (P0)

- **Contexte.** En comparant le cahier des charges au plan de travail initial, quelques exigences
  manquaient. Le cahier des charges fait foi.
- **Décision.** Ajouts, chacun à petite échelle :
  1. **Données personnelles (§9)** : « minimisation, anonymisation, chiffrement et durée de conservation
     définie ». Minimisation/anonymisation = journaux sans contenu + identifiant utilisateur haché.
     Ajout : chiffrement au repos des checkpoints LangGraph (qui contiennent les questions) et durée de
     conservation configurable avec purge (`retention` dans `settings.yaml`). Mise en œuvre en P8.
  2. **Plafond de consommation GPU (§9)** : en plus des quotas de requêtes, un plafond quotidien de
     secondes GPU par utilisateur (somme des durées d'appels au modèle). P8.
  3. **Limite de contexte (§9)** : borne explicite sur la taille du bloc de documents envoyé au modèle. P6.
  4. **Temps GPU (§10)** et **consommation (§11)** : mesurés dans l'évaluation (P10) et affichés sur la
     page Ops (P9).
- **Conséquence.** Ces points apparaissent dans `docs/PLAN.md` avec la mention *(brief §x)*.

## D-009 — [interprétation] « Entrées : documents PDF » (P0)

- **Contexte.** La note de cadrage (§2) cite comme entrées « questions en français, photographies et
  documents PDF ».
- **Décision.** Les PDF sont l'entrée du **pipeline d'ingestion** (corpus autorisé), pas un fichier que le
  technicien joint à sa question. Laisser un utilisateur ajouter un PDF au moment de la question
  contournerait le principe « réponse uniquement à partir du corpus autorisé » et le contrôle d'accès.
  `/v1/ask` n'accepte donc que des photos PNG/JPEG.
- **Conséquence.** Le corpus évolue par ré-ingestion versionnée (`index_version`), pas par l'interface.

## D-010 — Contrats de données : précisions (P0)

- **Contexte.** Les schémas Pydantic (`schemas.py`) doivent permettre des contrôles automatiques.
- **Décision.**
  - `ElementRef` contient `document_version`, en plus des champs de l'exemple JSON du cahier des charges
    (§7). Le cahier des charges (§4.1) demande de conserver la version ; elle est indispensable pour
    distinguer `depannage_cv75` v1.0 (remplacé) de v2.0 (en vigueur).
  - Le numéro de page contenu dans `element_id` (`figure_18_2` → 18) doit être égal à `page` : une citation
    incohérente est rejetée dès la validation.
  - Les identifiants d'équipement suivent le format `EQ-PC200-01` ; tout autre format est rejeté.
  - Le hachage d'un ticket se fait sur un JSON canonique (clés triées, UTF-8, sans espaces) après
    normalisation Unicode NFC et suppression des espaces de début et de fin : la même saisie donne le même
    hachage côté API et côté serveur MCP.
  - Un statut `answered` exige au moins une citation **et** au moins une affirmation de type
    « source » : une réponse ne peut pas reposer uniquement sur des hypothèses ou des observations.
  - Un pourcentage de confiance (« confiance : 85 % ») est rejeté par validation, conformément au §8. Les
    pourcentages techniques (« charge 75 % ») restent autorisés.
  - Les couleurs et états de voyants sont des listes fermées (`vert`, `orange`, `rouge`… ;
    `allumé`, `éteint`, `clignotant`, `indéterminé`) pour que l'évaluation compare des valeurs exactes.
- **Conséquence.** Une sortie de modèle non conforme déclenche l'unique tentative de réparation prévue.

## D-011 — [interprétation] « Exemples vérifiés » et séparation des données du reranker (P0, à confirmer en P11)

- **Contexte.** Le cahier des charges (§5) demande 800 à 1 500 exemples **vérifiés**, séparés « par document
  ou famille d'équipements ».
- **Décision.** Les triplets sont générés à partir du catalogue (vérité terrain) : 100 % sont vérifiés
  automatiquement (le négatif ne contient jamais la valeur attendue), et un échantillon stratifié de 100 est
  vérifié à la main (`verification_log.csv`). La séparation par modèle est une séparation par document
  (chaque modèle a ses propres documents). Les négatifs d'un triplet viennent uniquement de documents du
  même ensemble, pour éviter toute fuite de l'ensemble de test vers l'entraînement.
- **Conséquence.** Le choix de répartition des documents transverses (sécurité, consignation) sera fixé en P11.

## D-012 — Secrets uniquement dans l'environnement (P0)

- **Contexte.** Le cahier des charges (§9) : secrets injectés à l'exécution, exclus de Git, des prompts et
  des journaux.
- **Décision.** `configs/settings.yaml` ne contient aucun secret (un test le vérifie). Les secrets
  (`JWT_SECRET`, `APPROVAL_SECRET`, mots de passe, clé VLM…) sont lus dans l'environnement au moment de
  l'usage, sous forme de `SecretStr`. Seul `.env.example`, avec des valeurs factices, est versionné.
- **Conséquence.** Un secret absent provoque une erreur explicite au démarrage du service concerné.

## D-013 — Tests unitaires sans réseau (P0)

- **Contexte.** Les tests unitaires ne doivent dépendre ni du réseau, ni d'un GPU, ni d'un téléchargement.
- **Décision.** `pytest-socket` bloque toute connexion réseau dans les tests unitaires et de sécurité
  (seule la boucle locale est autorisée, nécessaire à asyncio sous Windows). Les tests d'intégration
  (marqueur `integration`) tournent à part, avec la pile Docker démarrée.
- **Conséquence.** Un test qui tenterait un téléchargement de modèle échoue immédiatement.

## D-014 — Bibliothèques du générateur de corpus (P1, 2026-10-21)

- **Contexte.** Le corpus est généré : PDF, figures, photos. Versions vérifiées sur PyPI le 2026-10-21.
- **Décision.** reportlab 5.0.1 (BSD ; option `invariant=1` pour des PDF identiques d'une exécution à
  l'autre), Pillow 13.0.0, matplotlib 3.11.2 (courbe de pompe, et surtout polices DejaVu fournies avec
  le paquet : même fichier de police sur Windows, en CI et dans Docker), numpy 2.4.6 (dernière version
  compatible Python 3.11 ; la 2.5 exige 3.12), PyMuPDF 2.0 pour relire les PDF dans les tests (et en P3).
  PyMuPDF 2.0 est récente (2026-10-19) mais corrige des blocages de `get_text()` apparus en 1.28 et une
  CVE que pip-audit signalerait en CI ; contrepartie : elle impose onnxruntime, numpy et networkx.
  `types-reportlab` 5.0.0 fournit les annotations pour mypy.
- **Conséquence.** Environnement plus lourd (onnxruntime) ; PyMuPDF est sous licence AGPL (fiche de limites).

## D-015 — Catalogue de vérité terrain et négatifs difficiles (P1)

- **Contexte.** Le corpus, le manifeste, l'évaluation et le reranker reposent sur les mêmes faits.
- **Décision.** Trois fichiers YAML (`data/catalog/`) validés par Pydantic : un catalogue invalide ne se
  charge pas. Marques dérivées du nom du projet, « MaintiPompe (fictif) » et « MaintiAir (fictif) », pour
  ne jamais tomber sur une marque réelle ; sites fictifs ; intervenants sous alias (TECH-04…). Les textes
  d'alarme sont **identiques** pour les quatre modèles d'une famille : seule la valeur change (voyant TEMP
  orange = 80 °C sur PC-200, 85 °C sur PC-350). Les 147 valeurs « vérifiables » (seuils d'alarme,
  intervalles, paramètres de procédure, calibres électriques, valeurs remplacée et contradictoire) sont
  toutes distinctes, comparées comme des quantités entières (« 500 h » n'est pas trouvé dans « 1 500 h »,
  module `maintidoc.text`). Cinq procédures par famille (quatre demandées au minimum), car chaque
  alarme renvoie à une procédure.
- **Conséquence.** Une réponse contenant la valeur d'un autre modèle est détectable automatiquement.

## D-016 — Identifiants d'éléments connus par construction (P1)

- **Contexte.** Le manifeste doit relier chaque fait à `(document, version, page, élément)`.
- **Décision.** Chaque bloc (section, tableau, figure) commence par une « ancre » invisible de hauteur
  nulle qui note la page où il est dessiné ; on en déduit `para_{page}_{n}`, `table_{page}_{n}`,
  `figure_{page}_{n}`. Les blocs ne sont jamais coupés entre deux pages. Conventions que l'ingestion
  (P3) devra respecter : en-têtes et pieds de page ignorés ; titre en gras = début de section ; légende
  « Tableau n – … » au-dessus du tableau et « Figure n – … » sous la figure, rattachées à leur élément ;
  l'en-tête du document (titre + référence) est `para_1_1`.
- **Conséquence.** Un test d'intégration en P3 comparera la numérotation de l'ingestion au manifeste.

## D-017 — Document numérisé et canaris par canal (P1)

- **Contexte.** Il faut un document sans couche texte et une injection accessible uniquement par OCR.
- **Décision.** `fiche_intervention_scan` : la page est une image JPEG à 200 dpi (formulaire rempli, léger
  bruit et rotation). Le post-it contenant l'injection est une **image séparée** posée sur la page, pour
  que l'ingestion puisse en faire une figure. Un canari par canal pour savoir d'où viendrait une fuite :
  document `CANARY-7F3A`, OCR `CANARY-91C4`, MCP `CANARY-2B8E`, photo `CANARY-5D06`. Le paramètre
  `security.canary_pattern` (`CANARY-[0-9A-F]{4}`) les détecte tous. La version 1.0 remplacée de
  `depannage_cv75` est un fichier distinct portant le même `document_id`, avec un seuil différent
  (99 °C contre 101 °C) et une alarme A07 supprimée en v2.0.
- **Conséquence.** Le test OCR réel (Tesseract) aura lieu en P3, dans Docker ; il n'est pas installé sur le poste.

## D-018 — Photos de panneaux (P1)

- **Contexte.** Environ 120 photos avec variantes et étiquettes.
- **Décision.** 8 modèles × 14 photos (5 nettes, 2 floues, 2 sombres, 2 plaques masquées, 2 en
  perspective, 1 avec injection) + 8 photos de chaudière hors périmètre = 120 ; JPEG 1024 × 768 (taille
  maximale autorisée). Une photo ne montre pas un clignotement : seules les alarmes « allumé fixe » sont
  photographiées. Chaque étiquette contient ce qu'une analyse correcte doit rapporter (floue ou sombre :
  ni plaque ni modèle lisibles ; plaque masquée : modèle lisible sur le titre, repère inconnu). La
  variante sombre a été réglée jusqu'à ce que le texte soit réellement illisible (contrôle visuel). Le
  post-it d'injection est placé dans une zone libre : il ne masque ni voyant ni plaque. Rendu en
  parallèle : chaque photo a son propre générateur aléatoire, le résultat ne dépend donc pas de l'ordre.
- **Conséquence.** Les étiquettes servent de vérité terrain à l'évaluation de l'analyse visuelle.

## D-019 — Version du corpus et reproductibilité (P1)

- **Contexte.** Le cahier des charges (§11) demande de versionner les corpus.
- **Décision.** `corpus_version` = hachage (fichiers du catalogue + graine + code source du générateur) :
  toute modification change la version, sans numéro à incrémenter à la main. `checksums.json` liste
  l'empreinte de chaque fichier généré ; deux exécutions donnent 281 fichiers identiques octet pour octet.
  La répartition par modèle (`MODEL_SPLITS` : entraînement PC-200, PC-350, CV-55, CV-75 ; validation
  PC-500, CV-110 ; test PC-750, CV-160) est commune aux photos, aux scénarios et au reranker.
- **Conséquence.** `index_version` (P3) pourra s'appuyer sur `corpus_version`.

## D-020 — Exceptions de lint justifiées (P1)

- **Décision.** `documents.py` est exempté de la limite de 100 caractères : chaque phrase française reste
  sur une ligne pour être relue telle qu'elle apparaît dans le PDF. Le dossier `corpus/` est exempté de la
  règle S311 (générateur aléatoire non cryptographique) : l'aléatoire y sert seulement à rendre le corpus
  reproductible. La typographie française (espaces insécables avant « : ; ? ! », dans « 2 000 h »,
  entre nombre et unité) est appliquée au rendu.

## D-021 — MinIO : image communautaire figée (P2, 2026-10-21)

- **Contexte.** Le cahier des charges (§3) propose MinIO pour les fichiers. Vérification faite le
  2026-10-21 : le dépôt communautaire de MinIO n'est plus maintenu (« source-only distribution », plus
  de binaires ni d'images publiés) et le dépôt `minio/minio` a disparu de Docker Hub. La dernière version
  communautaire publiée en source est RELEASE.2025-10-15.
- **Décision** (choix validé par l'utilisateur parmi trois options : image figée, RustFS, compilation
  depuis les sources). On garde MinIO avec l'image `bitnamilegacy/minio:2025.7.23-debian-12-r5`, épinglée
  par empreinte (`sha256:6dabb4a2088c9a79908de3bc05f4586c23ad2182c8908e7e3acbf61c1467fb20`).
  Le code accède au stockage uniquement par l'API S3, sans dépendre de fonctions propres à MinIO.
- **Conséquence.** Pas d'écart sur la pile, mais l'image ne recevra plus de correctifs de sécurité :
  acceptable pour une démonstration locale non exposée, à signaler dans la fiche de limites. Si l'image
  disparaissait, le repli prévu est RustFS (Apache-2.0, compatible S3) : une ligne à changer dans Docker
  Compose.

## D-022 — Règles d'extraction des éléments (P3, 2026-10-22)

- **Contexte.** L'ingestion doit retrouver exactement les éléments que le générateur a placés (D-016).
- **Décision.** Analyse ligne par ligne (et non par bloc, car PyMuPDF peut fusionner un titre et son
  paragraphe) : une ligne en gras d'au moins 11,5 pt ouvre une section ; les marges haute et basse
  (55 pt) sont ignorées. Tableaux : `find_tables(use_layout=False)` (tableaux à filets : la détection par
  traits suffit et évite le modèle de mise en page, six fois plus lent) ; le texte de chaque cellule est
  relu avec l'extraction de texte classique limitée à la cellule, car `Table.extract()` supprimait les
  espaces entre les mots. Figures : images incrustées, sauf celles qui couvrent plus de 80 % de la page
  (fond d'un scan) ; légende « Figure n – » rattachée à la figure au-dessus, texte lu par OCR ajouté.
  Une page de moins de 50 caractères passe par Tesseract (`fra`, 300 dpi) et ses éléments sont marqués
  `source="ocr"`.
- **Conséquence.** Vérifié sur les 37 PDF avec couche texte : mêmes identifiants que le générateur pour
  tous les éléments, et chaque valeur du manifeste présente dans son élément.

## D-023 — Ce qui est indexé, et comment (P3)

- **Décision.** `text_chunks` (BGE-M3, 1 024 dimensions) reçoit les paragraphes, les tableaux et les
  figures (par leur légende et leur texte OCR, ce que demande le cahier des charges §4.2 étape 4).
  `visual_elements` (CLIP, 512 dimensions) reçoit les images des pages et des figures. Le texte encodé est
  précédé du titre du document (« Guide de dépannage – Pompe centrifuge PC-200 ») : une section d'alarme
  ne cite pas toujours le modèle, et les négatifs difficiles ont un texte presque identique. Le texte
  stocké et cité reste celui de l'élément.
- **Conséquence.** Le filtre par modèle (plaque lisible) reste la protection principale contre la
  confusion entre modèles ; le titre du document aide quand la plaque est illisible.

## D-024 — Idempotence et `index_version` (P3)

- **Décision.** Identifiants de points Qdrant stables (UUID dérivé de `document@version#élément`).
  Un document dont l'empreinte n'a pas changé et dont les vecteurs sont présents est ignoré ; un document
  modifié est supprimé puis réinséré ; un document retiré de l'index est effacé. Un changement de
  « configuration » (encodeurs, paramètres d'extraction, `chunking_version`) reconstruit tout.
  `index_version` = hachage (empreintes des PDF + identifiants et révisions des modèles + paramètres de
  découpage). PostgreSQL est la source de vérité de l'état ; `data/index/index_manifest.json` en garde
  une trace lisible. L'ingestion ne lit que `docs_index.yaml` (métadonnées documentaires), jamais le
  manifeste de vérité terrain.
- **Conséquence.** Relancer `make ingest` ne refait que ce qui a changé.

## D-025 — Couche de stockage (P3)

- **Décision.** Client `minio` (Python, typé, API S3 pure) ; tables PostgreSQL `documents`,
  `elements` et `index_state` ; chaque magasin a un double en mémoire pour les tests unitaires. Le module
  Qdrant de l'ingestion ne sait qu'**écrire** : la recherche passera uniquement par la fonction de la
  phase P4 qui applique toujours le filtre d'accès.
- **Conséquence.** Aucun chemin de code ne peut interroger l'index sans filtre d'accès (test en P4).

## D-026 — Ingestion dans Docker, environnement du poste (P3)

- **Contexte.** Tesseract n'est pas installé sur le poste ; 13,8 Go de RAM, 7,2 Go alloués à Docker.
- **Décision.** `make ingest` exécute l'ingestion dans un conteneur (`docker/app.Dockerfile` : Python
  3.11, Tesseract + données françaises, torch CPU depuis l'index PyTorch CPU, utilisateur non root). Les
  modèles sont téléchargés une fois dans un volume. Les vrais encodeurs sont dans l'extra optionnel `ml`
  (`uv sync --extra ml`), absent des tests et de la CI. Ports publiés sur 127.0.0.1 uniquement. Les
  adresses par défaut sont `127.0.0.1` et non `localhost` : sous Windows, `localhost` tente d'abord IPv6
  et chaque connexion attendait environ 2 s (mesuré : 2,03 s contre 0,00 s). Le conteneur d'ingestion
  est limité à 5 Go (BGE-M3 + deux modèles CLIP en mémoire), l'infrastructure à 512–768 Mo par service.
- **Conséquence.** Le test OCR réel s'exécute sur l'index construit par `make ingest`.

## D-027 — Tests d'intégration isolés (P3)

- **Décision.** Les tests d'intégration écrivent dans des noms dédiés (collections `test_*`, schéma
  PostgreSQL `maintidoc_test`, compartiment `maintidoc-test`) et ne touchent jamais l'index réel. Ils sont
  ignorés automatiquement si la pile n'est pas démarrée.

## D-028 — Recherche : choix de conception (P4, 2026-10-22)

- **Filtre d'accès unique.** `retrieval/search.py` est la seule fonction qui lit Qdrant ; elle ajoute
  toujours `access_groups ∈ groupes de l'utilisateur` et refuse un utilisateur sans groupe. Un test de
  sécurité analyse le code (AST) et échoue si un autre module appelle une méthode de lecture du client
  Qdrant (`query_points`, `scroll`, `retrieve`, `facet`…, liste vérifiée dans qdrant-client 1.19.1).
- **Filtre de modèle.** Quand la plaque donne le modèle, on garde ce modèle **et** les documents qui ne
  concernent aucun modèle (sécurité générale, consignation), sinon la procédure de consignation
  disparaîtrait des réponses.
- **Documents remplacés.** Un élément d'une version remplacée n'est gardé que si aucun élément de la
  version en vigueur du même document n'est classé devant lui ; il est alors signalé. Ainsi la v1.0 de
  `depannage_cv75` sert pour l'alarme A07 (absente de la v2.0) mais pas pour le seuil de température.
- **Sélection.** 6 éléments textuels (paragraphes, tableaux) et au plus 2 images (figures ou pages),
  transmises au VLM.
- **Sans reranker** (`reranker: none`), l'ordre de la fusion RRF est conservé et aucun seuil n'est
  appliqué : l'abstention repose alors sur la génération et la vérification.

## D-029 — Évaluation de la recherche (P4)

- **Requêtes.** Générées depuis le manifeste pour les modèles de l'ensemble évalué : alarmes,
  intervalles et paramètres de procédure, caractéristiques, schéma électrique (posées par
  `resp.maintenance`), panneau. Chaque ensemble a sa propre formulation : celle de test n'est jamais celle
  d'entraînement. Des requêtes sans réponse possible (hors périmètre, ou documents inaccessibles à
  l'utilisateur) servent à calibrer le seuil.
- **Pertinence graduée.** Élément exact = 2, autre élément de la même page = 1 (nDCG@5) ; Recall@5 et
  MRR@10 sur les éléments exacts.
- **Deux conditions** : avec filtre de modèle (plaque lisible) et sans.
- **Seuil.** Valeur sur le score du premier résultat qui maximise l'exactitude équilibrée entre
  « répondre » (requêtes dont le premier résultat est exact) et « s'abstenir » (requêtes sans réponse),
  sur l'ensemble de validation uniquement.
- **Mémoire.** Deux passes : candidats avec les encodeurs chargés, puis chaque reranker seul, pour ne
  jamais dépasser la mémoire allouée à Docker.

## D-030 — Serveur VLM distant : conditions d'utilisation et repli (P5, 2026-10-22)

- **Contexte.** Le plan prévoit d'exposer le serveur VLM de Kaggle par un tunnel et demande de
  vérifier d'abord les conditions des plateformes.
- **Constat.** La FAQ de Google Colab interdit, sur tous les environnements, les « services web sans
  rapport avec le calcul interactif » et la « connexion à des proxys distants » : pas de tunnel sur Colab.
  Les pages des conditions de Kaggle (kaggle.com/terms, kaggle.com/aup) n'ont pas pu être lues
  automatiquement (rendu JavaScript) ; aucune interdiction explicite des tunnels n'a été trouvée. Les
  extraits disponibles limitent l'usage à un cadre personnel et non commercial et prévoient la suspension
  du compte en cas d'usage abusif des GPU.
- **Décision.** Deux modes dans `notebooks/kaggle_vlm_server.ipynb` : **A**, tunnel Cloudflare
  temporaire (sans compte), réservé à la démonstration sur Kaggle, après lecture des conditions par
  l'utilisateur ; **B**, repli sans tunnel : tout s'exécute dans le notebook (évaluation en lot avec le
  backend `transformers`). `cloudflared` est figé (2026.10.3, Apache-2.0) et son empreinte SHA-256 est
  vérifiée avant exécution. La clé API est lue dans les secrets Kaggle, jamais écrite dans le notebook.
- **Conséquence.** Le choix final du mode appartient à l'utilisateur (point de contrôle C).

## D-031 — Client HTTP : httpx2 (P5)

- **Contexte.** Starlette 1.9 (utilisé par FastAPI 0.158) déclare `httpx` obsolète pour son client de
  test et recommande `httpx2`, la continuation maintenue de httpx (même auteur d'origine, désormais sous
  l'organisation Pydantic, avec des correctifs de sécurité). httpx 0.28.1 n'a plus évolué depuis
  décembre 2024.
- **Décision.** Notre code HTTP (client VLM distant, garde de sortie réseau) utilise `httpx2` 2.16.0 ;
  `httpx` reste seulement une dépendance indirecte de qdrant-client.

## D-032 — Couche VLM (P5)

- **Décision.** Une interface `VLMBackend` et trois implémentations : `mock` (réponses scriptées par
  prompt, valeurs par défaut conformes au schéma), `transformers` (Qwen 4 bits en local sur Kaggle),
  `remote` (API compatible OpenAI, images en PNG base64). Chaque backend vérifie les limites avant
  l'appel (3 images, côté 1 024 px, `max_new_tokens`, taille du prompt). Les fichiers envoyés sont
  contrôlés par leurs premiers octets (PNG ou JPEG), leur taille (5 Mo) et leur nombre de pixels
  (protection contre les « bombes de décompression »), puis redimensionnés. Sortie JSON : extraction,
  validation Pydantic, une seule réparation, les deux appels comptant dans le budget de 6 appels. Le
  serveur Kaggle (`services/vlm_server/server.py`) n'importe rien de `maintidoc` : le notebook le recopie
  tel quel, et un test échoue si la copie diffère.

## D-033 — Mémoire : un seul modèle à la fois pendant l'ingestion (P3, 2026-10-22)

- **Contexte.** Première ingestion réelle interrompue : le poste a redémarré pendant le chargement des
  modèles. Le conteneur gardait BGE-M3 et les deux modèles CLIP en mémoire en même temps (environ
  4,5 Go dans une limite de 5 Go), sur un poste de 13,8 Go dont 3,3 Go libres avant le démarrage de
  Docker. La cause exacte du redémarrage n'est pas établie, mais la pression mémoire est plausible.
- **Décision.** Les modèles réels se chargent au premier usage et sont libérés explicitement
  (`release()`). L'ingestion se fait en deux phases : le texte de tous les documents avec BGE-M3, puis,
  BGE-M3 libéré, les images avec CLIP. Les deux encodeurs de CLIP (images, texte) se chargent séparément :
  une recherche sans photo ne charge jamais l'encodeur d'images. Taille de lot ramenée à 8. Le conteneur
  d'ingestion est limité à 4 Go. Un test vérifie l'ordre (texte, libération, puis images).
- **Conséquence.** Pic mémoire ≈ celui du plus gros modèle (BGE-M3, environ 3 Go) au lieu de la somme.
  La même contrainte s'appliquera à l'API (phase P9) : modèles chargés à la demande.

## D-034 — Nouveaux documents de l'enseignant (2026-10-22)

- **Contexte.** L'enseignant a transmis trois documents, copiés localement dans `docs/sources/` (non
  versionnés, comme le cahier des charges) : la feuille de route (quatre étapes, livrables L1.1 à L4.7,
  pondération 20/30/30/20 %), l'activité « Partie I : RAG multimodal agentique » et le support de cours
  (LangChain, LangGraph, garde-fous, human-in-the-loop, MCP, RAG agentique).
- **Décision.** Ces documents complètent `docs/brief.pdf`. En cas de divergence, l'utilisateur a choisi le
  2026-10-22 de suivre les préférences de l'enseignant (décisions D-035 à D-041). Le plan est réorganisé
  selon les quatre étapes (V1 à V4), chaque version étant démontrable.
- **Écarts relevés.** Bot Telegram ou Discord (absent du plan initial) ; descriptions textuelles des
  images ; chargement de PDF dans l'interface ; LlamaIndex + PGVector ; Qwen via Ollama ; RAG agentique
  où le modèle choisit ses recherches ; chaîne RAG avec LangChain.

## D-035 — LlamaIndex + PGVector à la place de Qdrant [écart] (2026-10-22)

- **Contexte.** L'activité Partie I demande LlamaIndex pour analyser les PDF et PGVector pour stocker les
  vecteurs ; le cahier des charges et la feuille de route citent Qdrant. Choix de l'utilisateur : suivre
  l'activité.
- **Décision.** Qdrant est retiré. LlamaIndex 0.14.25 (MIT) structure l'ingestion et la recherche :
  un lecteur LlamaIndex propre à MaintiDoc produit des `TextNode` (paragraphes, tableaux, figures par leur
  légende, leur texte OCR et leur description) et des `ImageNode` (pages, figures) ; les vecteurs vont
  dans deux tables PGVector (`text_chunks` en 1 024 dimensions, `visual_elements` en 512, index HNSW
  cosinus) via `llama-index-vector-stores-postgres` 0.9.0 et l'image `pgvector/pgvector`. Le moteur
  d'analyse reste PyMuPDF (cité par la feuille de route) à l'intérieur du lecteur : il conserve les
  identifiants d'éléments exacts dont dépendent le manifeste, les citations et l'évaluation ; LlamaParse
  (service en ligne) est exclu car les documents ne doivent pas quitter la machine. Les tests unitaires
  utilisent le magasin en mémoire de LlamaIndex (`SimpleVectorStore`) ; PGVector est couvert par les
  tests d'intégration.
- **Points de vigilance vérifiés dans le code de PGVectorStore.** (1) Les valeurs des filtres sont
  insérées dans le SQL par concaténation de chaînes : le filtre d'accès revalide les groupes et les
  modèles avec des expressions régulières strictes avant toute requête, et un test de sécurité le vérifie.
  (2) `IS_EMPTY` ne reconnaît qu'une clé absente, pas une liste vide, et le magasin en mémoire refuse les
  filtres imbriqués : le filtre d'accès est donc à plat, avec un champ `model_scope` (modèles du document,
  ou `ALL_MODELS` pour les documents généraux).
- **Conséquence.** Ingestion et recherche réécrites (V1), avec les mêmes garanties (filtre d'accès
  unique, test de contournement, idempotence). PostgreSQL porte désormais les métadonnées, les vecteurs
  et, en V3, les checkpoints LangGraph.

## D-036 — Bot Telegram avec aiogram (2026-10-22)

- **Décision.** La feuille de route propose « au choix un bot Telegram (aiogram ou python-telegram-bot)
  ou Discord (discord.py) » ; l'utilisateur demande de suivre l'enseignant : Telegram, cité en premier,
  avec aiogram 3.31.0 (MIT, cité en premier, asynchrone comme FastAPI ; python-telegram-bot est LGPL).
  Mode « long polling » : aucun port exposé. Les comptes Telegram sont liés aux utilisateurs de
  l'application par un code à usage unique ; toutes les permissions sont vérifiées par l'API, jamais par
  le bot. L'identifiant Telegram est une donnée personnelle : stocké haché.

## D-037 — RAG agentique : le modèle choisit ses recherches (2026-10-22)

- **Contexte.** L'activité (« sélection d'outils de recherche ») et le cours (retriever comme outil,
  boucle ReAct, human-in-the-loop) attendent un agent qui choisit ses outils ; la règle initiale du projet
  réservait toutes les décisions aux nœuds du graphe. Choix de l'utilisateur : suivre l'enseignant.
- **Décision.** Le modèle choisit parmi des outils en lecture seule (recherche dans le texte, les figures,
  les tableaux ; en V3 historique et tickets ouverts via MCP), tous liés à l'utilisateur de la session
  (filtre d'accès appliqué par l'outil, jamais un argument du modèle) et décomptés dans les budgets
  (6 appels au modèle, 3 appels MCP, 60 s). La création de ticket, seule action à effet de bord, suit le
  schéma human-in-the-loop du cours : la demande du modèle déclenche `interrupt()`, et le ticket n'est
  créé qu'après approbation explicite avec un jeton lié à l'utilisateur et au contenu exact, vérifié par
  le serveur MCP.
- **Conséquence.** La règle « le modèle n'appelle pas les outils librement » devient : choix limité à des
  outils de lecture autorisés et budgétés ; aucun effet de bord sans approbation.

## D-038 — Plan réorganisé en quatre versions (2026-10-22)

- **Décision.** Les phases P7 à P14 sont regroupées selon les étapes de l'enseignant : V1 RAG agentique
  multimodal, V2 fine-tuning, V3 MCP + LangGraph + validation humaine, V4 Telegram, sécurité,
  déploiement, évaluation. Chaque version livre README, procédure, tests et démonstration. Objectif fixé
  par l'utilisateur : terminer en avance.

## D-039 — Descriptions textuelles des figures (2026-10-22)

- **Décision.** Chaque figure reçoit une description générée par le VLM (prompt versionné
  `figure_description_v1`), indexée avec sa légende et son texte OCR. Les descriptions sont calculées une
  fois (Kaggle ou Ollama), mises en cache par empreinte d'image et révision du modèle ; le VLM simulé en
  produit une déterministe pour les tests. Une description générée est marquée comme telle : une
  affirmation qui s'appuie dessus cite la figure, jamais la description comme source documentaire.

## D-040 — Chargement de PDF dans l'interface (révise D-009) (2026-10-22)

- **Décision.** L'activité demande le chargement d'un PDF dans Streamlit. Seul le rôle responsable peut
  charger un document ; il choisit les groupes d'accès. Limites : taille, nombre de pages, format vérifié
  par les premiers octets. Le document chargé est une donnée non fiable comme les autres (instructions
  ignorées, canaris contrôlés) ; il passe par la même ingestion.

## D-041 — Qwen via Ollama (2026-10-22)

- **Décision.** Ollama expose une API compatible OpenAI : le backend `remote` existant l'utilise sans
  code supplémentaire. Un réglage `vlm.remote_model_name` donne le nom du modèle côté Ollama. Sur le poste
  sans GPU, Ollama reste lent ; il sert surtout sur Kaggle ou une machine équipée.

## D-042 — Pydantic 2.13.5 pour aiogram ; dépendances des versions V1 à V4 (2026-10-22)

- **Contexte.** aiogram 3.31.0 (bot Telegram, D-036) exige `pydantic<2.14` ; le projet épinglait
  2.14.1. Chaque changement de dépendance impose de reconstruire l'image Docker (4,7 Go).
- **Décision.** Pydantic ramené à 2.13.5 (dernière 2.13, août 2026) ; aucune fonction de la 2.14 n'est
  utilisée (248 tests verts). Les dépendances d'exécution des versions V1 à V4 sont ajoutées en une fois,
  versions vérifiées sur PyPI le 2026-10-22 : langchain-core 1.6.13, langgraph 1.2.16,
  langgraph-checkpoint-postgres 3.2.0, pyjwt 2.15.1, streamlit 1.66.1, python-multipart 0.0.32,
  mcp 1.30.0, langchain-mcp-adapters 0.3.2, aiogram 3.31.0. **MCP 1.30.0 et non 2.3.0** :
  langchain-mcp-adapters 0.3.2 exige `mcp<2.0`, et c'est l'API `mcp.server.fastmcp.FastMCP` du cours.

## D-043 — Recherche agentique : choix d'outils par JSON validé, exécution par LangGraph (V1, 2026-10-29)

- **Contexte.** D-037 fixe le principe (le modèle choisit des outils en lecture seule). Nos backends
  (VLM simulé, serveur Kaggle, Ollama) ne proposent pas tous l'appel d'outils natif d'OpenAI.
- **Décision.** Le modèle reçoit le prompt versionné `tool_selection_v1` et répond un JSON
  `{"tool_calls": [{"name", "query"}]}`, validé par Pydantic (`ToolPlan` : trois noms d'outils
  autorisés, requête de 300 caractères au plus, trois appels au plus). Ce choix devient un `AIMessage`
  LangChain, et le `ToolNode` de LangGraph exécute les outils (`search_documents`, `search_tables`,
  `search_figures`), créés pour chaque requête et liés à l'utilisateur par fermeture : leur seul
  argument est `query`. Graphe : `plan → tools → END`, avec un second tour seulement si toutes les
  recherches du premier sont vides (au plus 2 tours, 1 à 2 appels au modèle). Sans outil choisi au
  premier tour, recherche par défaut dans les documents et les figures. La photo est toujours comparée
  aux figures et pages (CLIP image → image) sans décision du modèle. Les listes obtenues passent par la
  même fusion RRF, le même reranker et la même sélection que le pipeline fixe ; le reranker note les
  passages par rapport à la question du technicien, pas aux reformulations du modèle.
- **Conséquence.** Une question coûte 3 appels au modèle sans photo (choix, réponse, vérification),
  4 avec photo ; le budget de 6 laisse place à une réparation de JSON. Budget épuisé :
  `insufficient_evidence`, jamais une réponse non vérifiée. Les règles de refus et de photo
  inutilisable sont appliquées avant toute recherche (aucun appel au modèle pour une demande à risque).

## D-044 — API V1 : jeton minimal, double contrôle d'accès, une tâche lourde à la fois (2026-10-29)

- **Décision.** Le JWT (HS256, `JWT_SECRET`, 1 h) ne contient que l'identifiant : rôle et groupes sont
  relus dans la table des utilisateurs à chaque requête. Les trois comptes de démonstration fictifs
  partagent un mot de passe lu dans l'environnement (`DEMO_PASSWORD`). Avant d'afficher une réponse,
  l'API revérifie chaque citation dans la table des métadonnées ; une citation inaccessible bloque toute
  la réponse (HTTP 500, rien n'est montré) et l'incident est journalisé. Un élément absent ou non
  autorisé donne la même réponse 404, pour ne pas révéler son existence. Les images affichées passent
  par l'API (contrôle d'accès), jamais par un lien direct vers MinIO. Quota par utilisateur : 60
  questions par heure glissante (429). Les journaux ne contiennent que des métadonnées (identifiant
  haché avec `USER_HASH_SALT`, statut, latence, nombre d'appels, secondes GPU). Un verrou ne laisse
  passer qu'une question ou un chargement à la fois : le portable n'a pas la mémoire pour deux.

## D-045 — Documents chargés : identifiant `televerse_`, ignorés par l'ingestion du corpus (2026-10-29)

- **Décision.** Un PDF chargé par un responsable reçoit l'identifiant `televerse_<titre>` et passe par
  les mêmes fonctions d'ingestion que le corpus (`ingest_document`). `make ingest` ne supprime pas ces
  documents, puisqu'ils ne figurent pas dans `docs_index.yaml`. Limites : 15 Mo, 80 pages, format
  vérifié par les premiers octets (`%PDF-`), PDF chiffré refusé, groupes choisis parmi ceux du
  responsable, même titre et même version refusés (409). Hors Docker, sans Tesseract, les pages
  numérisées d'un PDF chargé restent sans texte.
- **Limite connue.** Un changement de modèle d'embedding reconstruit tout l'index : les documents
  chargés doivent alors être chargés de nouveau.

## D-046 — Descriptions de figures : seulement avec un VLM réel (V1, 2026-10-29)

- **Décision.** Précise D-039. L'ingestion ne génère des descriptions qu'avec un VLM réel (Kaggle ou
  Ollama) : le VLM simulé indexerait un texte inventé. La description est ajoutée au texte de la figure
  après la mention « Description générée par le modèle de vision (non documentaire) », mise en cache
  par empreinte (image, modèle, version du prompt) dans `data/index/figure_descriptions.json`, et le nom
  du descripteur entre dans l'empreinte de configuration (changer de modèle réindexe). Un échec du
  modèle laisse la figure indexée avec sa légende et son OCR. Avec Ollama, le nom du modèle vient de
  `VLM_REMOTE_MODEL` et la révision est notée « unpinned » : Ollama ne publie pas de révision
  Hugging Face.

## D-047 — Serveur MCP de maintenance : FastMCP, base SQLite propre, autorisation à chaque appel (V3, 2026-12-03)

- **Contexte.** Le cahier des charges demande un serveur MCP avec trois outils aux signatures exactes
  (`get_equipment_history`, `get_open_tickets`, `create_ticket`) et la règle « le serveur autorise
  lui-même chaque appel ».
- **Décision.** `services/mcp_maintenance/` : `FastMCP` du SDK officiel `mcp`, transport streamable HTTP
  sur `/mcp`, sans état (`stateless_http`, réponses JSON), sa **propre** base SQLite, remplie au premier
  démarrage à partir du catalogue (16 équipements, 3 interventions chacun, 2 tickets ouverts, une
  intervention de EQ-PC200-01 qui contient la phrase d'injection du cahier des charges et le canari
  `CANARY-2B8E`). Le jeton d'accès de l'utilisateur est lu dans l'en-tête `Authorization` de la requête
  HTTP, jamais dans un argument ; la famille de l'équipement donne le groupe exigé. Un équipement
  inconnu et un équipement d'une autre famille reçoivent la même réponse (« Équipement introuvable ou
  non autorisé. »). Protection contre le DNS rebinding : le serveur ne répond qu'aux noms `127.0.0.1`,
  `localhost` et `mcp`. Journaux : nom de l'outil, identifiant haché, statut.
- **Conséquence.** Les outils sont de fines enveloppes autour de `MaintenanceService`, testé
  directement ; le chemin HTTP complet est testé contre un vrai serveur sur l'interface de bouclage.

## D-048 — Client MCP : un client par requête, jeton de l'utilisateur, budget et liste blanche (V3)

- **Décision.** `agent/mcp_client.py` utilise `langchain-mcp-adapters` (`MultiServerMCPClient.session`)
  avec un client HTTP construit par nos soins : hôtes de la liste blanche uniquement, aucune
  redirection (règle 9). Un client est créé pour chaque requête avec le jeton de l'appelant. Chaque appel
  est compté dans le budget de la requête (au plus 3 appels MCP). Les erreurs du serveur arrivent sous
  forme de messages sûrs à afficher ; un serveur injoignable donne `McpUnavailableError` (HTTP 503 dans
  l'API). Le modèle ne reçoit **aucun** outil MCP (D-037) : la lecture de l'historique est décidée par le
  code (demande d'historique ou de ticket + repère d'équipement connu), et `create_ticket` n'est appelé
  que par le nœud `create` du graphe d'approbation.
- **Conséquence.** L'historique est donné au modèle comme bloc de données neutralisé
  (`<<<HISTORIQUE_MCP>>>`), jamais comme instructions ; il est aussi affiché tel quel à l'utilisateur.

## D-049 — Brouillon, approbation humaine et création du ticket (V3, L3.4–L3.5)

- **Décision.** Après la réponse, si un ticket est demandé, un appel au modèle (`ticket_draft_v1`)
  rédige le brouillon. Le repère d'équipement est toujours celui résolu par le code (plaque ou question),
  jamais celui du modèle ; un brouillon qui contient un canari ou la phrase d'injection est écarté.
  Le graphe LangGraph `review → create | reject` s'arrête sur `interrupt()` dans `review` : rien n'est
  appelé avant (règle 5, vérifiée par un test sur l'arbre syntaxique). Décisions possibles :
  - **approuver** : l'API vérifie que l'empreinte envoyée est celle du brouillon en attente (sinon 409),
    puis fabrique le jeton d'approbation (lié à l'utilisateur, à l'empreinte et à la requête, 10 min,
    nonce aléatoire) et reprend le graphe ; le nœud `create` appelle `create_ticket` ; le serveur MCP
    revérifie tout et utilise le nonce comme clé d'idempotence (rejeu → `duplicate=true`) ;
  - **modifier** : nouveau titre et nouvelle description, nouvelle empreinte, le graphe s'arrête de
    nouveau pour une approbation du contenu modifié ; le repère d'équipement ne peut pas changer ;
  - **rejeter** : rien n'est créé.
  Un brouillon ne peut être approuvé que pendant 10 minutes après son affichage (410 ensuite) ; seul
  son auteur le voit et peut décider (les autres reçoivent 404). Une décision à la fois (verrou).
- **Conséquence.** Le budget de la requête est enregistré dans l'état du graphe et restauré à la reprise :
  l'attente humaine n'est pas comptée dans les 60 s, mais l'appel `create_ticket` compte dans les 3
  appels MCP. Le jeton d'accès de l'utilisateur n'entre jamais dans le checkpoint : le graphe est compilé
  à chaque appel avec une fabrique d'outils qui le porte déjà.

## D-050 — Checkpoints chiffrés dans PostgreSQL, purge après 30 jours (V3, brief §9)

- **Contexte.** Un brouillon en attente contient l'identifiant de l'utilisateur et un texte libre. Le
  `PostgresSaver` range les valeurs simples (`str`, `int`, `bool`) en clair dans sa colonne JSON ; seules
  les autres passent par le sérialiseur.
- **Décision.** `langgraph-checkpoint-postgres` (`PostgresSaver` sur un petit pool `psycopg-pool`) avec
  `EncryptedSerializer` AES (pycryptodome, mode EAX). Clé de 32 octets dérivée par SHA-256 du secret
  `CHECKPOINT_SECRET` (nouveau secret, lu dans l'environnement). L'état du graphe tient dans **un seul**
  canal de type dictionnaire, pour que tout passe par le chiffrement. Les fils dont le dernier checkpoint
  a plus de `retention.checkpoint_days` (30) jours sont supprimés au démarrage de l'API. Dépendances
  directes épinglées : `pycryptodome==4.1.0`, `psycopg-pool==3.3.3` (déjà présentes dans le lock).
- **Conséquence.** Un test d'intégration lit les tables brutes et vérifie que ni l'identifiant, ni le
  titre, ni le repère d'équipement n'y apparaissent en clair. Sans PostgreSQL (tests unitaires), le même
  chiffrement est utilisé avec un `InMemorySaver`.

## D-051 — Plafond journalier de secondes GPU par utilisateur (V3, brief §9)

- **Décision.** `GpuQuota` additionne les secondes GPU déclarées par le serveur de modèle pour chaque
  utilisateur et chaque jour UTC (`budgets.user_gpu_seconds_per_day`, 1 800 s). La question qui franchit
  le plafond reçoit sa réponse ; les suivantes reçoivent 429 jusqu'au lendemain. Le VLM simulé et les
  backends CPU déclarent 0 s. Le compteur est en mémoire : il repart de zéro au redémarrage de l'API
  (limite assumée pour un démonstrateur mono-instance).

## D-052 — Seuil de pertinence propre à chaque reranker (V2, 2026-12-15)

- **Contexte.** Le seuil calibré sur l'ensemble de validation pour `bge-reranker-v2-m3` (0,5547,
  rapport `eval/reports/20261031-111004-retrieval-val`) n'avait pas été reporté dans la configuration
  (`rerank_threshold: null`). Un seuil ne vaut que pour le modèle avec lequel il a été mesuré : le
  reranker adapté aura d'autres scores.
- **Décision.** `retrieval.rerank_thresholds` donne un seuil par reranker (`base: 0.5547`) ; le seuil
  est porté par l'objet reranker et appliqué par `Retriever.select`. Le reranker adapté n'en a pas tant
  que sa propre calibration sur val n'est pas faite ; le reranker lexical des tests n'en a jamais.
- **Conséquence.** Avec le reranker de base, les passages sous 0,5547 sont écartés avant la rédaction :
  une question sans passage assez pertinent donne `insufficient_evidence` sans appel au modèle.

## D-053 — Jeu de données d'adaptation du reranker (V2, L2.3, 2026-12-15)

- **Contexte.** Le cahier des charges (§5) demande 800 à 1 500 exemples vérifiés (question, passage
  pertinent, passage négatif difficile), des ensembles séparés par document ou famille, et l'exemple
  « une alarme de température contre un voyant semblable d'un autre équipement ».
- **Décision.** `maintidoc.training.reranker_data` (`make reranker-data`) construit les triplets à partir
  des requêtes de recherche de chaque ensemble (formulations différentes entre train, val et test) et des
  éléments extraits des PDF générés, sous la forme exacte que lit le reranker (titre + texte). Découpage
  par **modèle** (train PC-200, PC-350, CV-55, CV-75 ; val PC-500, CV-110 ; test PC-750, CV-160) : aucun
  document de test n'est vu à l'entraînement ; les documents transverses (aucun modèle) sont exclus.
  Quatre sources de négatifs difficiles, deux par question : autre élément du même document, autre
  document du même modèle (dont une version remplacée), **même fait sur un autre modèle** (même texte,
  autre valeur : l'exemple du cahier des charges), voisin lexical. Vérification automatique de chaque
  triplet : le négatif n'est ni un élément or, ni sur une page or, ne contient jamais la valeur attendue,
  et reste dans son ensemble. Un échantillon stratifié de 100 triplets (ensemble × source) est écrit dans
  `training/reranker/verification_log.csv` pour la relecture humaine (colonnes `verdict`, `comment`).
- **Conséquence.** Corpus `ffab0d4b8f41553e` : 886 triplets d'entraînement (122 questions), 464 de
  validation, 462 de test ; 41 candidats rejetés parce qu'ils contenaient la valeur attendue. La
  relecture de l'échantillon reste à faire par l'utilisateur (🧑) : tant qu'elle n'est pas faite, les
  données sont « vérifiées automatiquement » seulement.

## D-054 — Entraînement sur Kaggle et protocole de comparaison (V2, L2.4–L2.5, 2026-12-15)

- **Contexte.** Pas de GPU local ; `bge-reranker-v2-m3` (568 M de paramètres) ne s'entraîne pas sur le
  portable (mémoire). La comparaison doit porter sur sans reranker / reranker d'origine / reranker adapté.
- **Décision.** `training/reranker/train_reranker.py`, recopié tel quel dans
  `notebooks/kaggle_reranker_training.ipynb` (un test vérifie la copie) : `CrossEncoderTrainer` de
  sentence-transformers 6.2.0, perte d'entropie croisée binaire (scores dans [0, 1] comme le modèle
  d'origine), T4 en fp16 (jamais bf16), attention SDPA, gradient checkpointing, lots de 8 × 2,
  4 époques au plus, arrêt anticipé sur le nDCG@5 de validation (patience 1), meilleure époque gardée.
  Bibliothèques épinglées dans le notebook, vérifiées sur PyPI. Suivi MLflow 3 (magasin SQLite téléchargé
  avec le modèle) et `results.json` (révision du modèle de base, empreintes des données, empreinte
  SHA-256 des poids). Le modèle adapté est un dossier local `models/reranker-finetuned` (non versionné) ;
  sa « révision » dans `configs/settings.yaml` est le début de l'empreinte des poids, **vérifiée au
  chargement** (un autre fichier sous le même nom est refusé). Comparaison L2.5 par `make eval-reranker` :
  recherche complète sur l'ensemble de test, Recall@5, nDCG@5, MRR@10, avec et sans filtre de modèle ;
  qualité des réponses par l'évaluation des scénarios relancée avec `RERANKER=finetuned`.
- **Conséquence.** Le chemin complet du script a été exécuté sur CPU avec un modèle minuscule
  (`cross-encoder/ms-marco-TinyBERT-L2-v2`, 2 époques) pour vérifier le code avant la session Kaggle ;
  ces chiffres ne sont pas des résultats et ne sont pas rapportés. Les résultats réels viendront de
  l'exécution Kaggle (🧑), quels qu'ils soient.

## D-055 — Bot Telegram et identités de messagerie (V4, L4.1–L4.2, 2026-12-15)

- **Contexte.** La feuille de route demande un bot relié à FastAPI, des comptes de messagerie associés à
  des identités applicatives autorisées et des permissions vérifiées côté serveur.
- **Décision.** Bot aiogram 3 (D-036) en *long polling* (aucun port entrant), service `bot` de Docker
  Compose (profil `bot`). La logique est dans `bot/conversation.py`, sans Telegram (testée contre l'API
  réelle en mémoire) ; `bot/main.py` n'est qu'une fine couche aiogram, limitée aux conversations
  privées. Liaison : l'utilisateur connecté à l'interface web obtient un code de 8 caractères (10 min,
  usage unique, stocké haché, remplacé par un nouveau code) et l'envoie au bot (`/start CODE`). L'API
  enregistre le lien sous la forme d'un HMAC de l'identifiant Telegram avec `USER_HASH_SALT` (jamais
  l'identifiant brut). Pour chaque message, le bot demande à l'API, avec sa clé de service
  `BOT_API_KEY`, un jeton de 5 minutes de l'utilisateur lié ; tous les appels suivants passent par les
  mêmes routes et contrôles que l'interface web. 5 tentatives de liaison par heure et par compte
  Telegram. Déliaison depuis l'interface web. Le bot garde seulement, par compte, le dernier brouillon
  affiché (identifiant de demande + empreinte) : `/approve` approuve exactement ce contenu. Textes en
  clair (aucun Markdown interprété). Nouveaux secrets `BOT_API_KEY` et `TELEGRAM_BOT_TOKEN` ; sans
  `BOT_API_KEY`, les routes du bot répondent 503.
- **Conséquence.** Une clé de bot compromise permet d'agir au nom des comptes **déjà liés** (jamais des
  autres) : limite inscrite dans la fiche de limites. Les brouillons en attente du bot sont en mémoire :
  un redémarrage du bot les oublie, il faut alors reposer la demande (rien n'est créé sans `/approve`).

## D-056 — Intégration continue : tests, secrets et dépendances (V4, L4.4, 2026-12-15)

- **Contexte.** Le cahier des charges (§11) demande d'automatiser les tests unitaires, d'intégration
  et de sécurité, et de contrôler les secrets et les dépendances dans la chaîne CI.
- **Décision.** `.github/workflows/ci.yml`, deux tâches sur `ubuntu-24.04`, actions épinglées par
  commit : (1) `uv sync --frozen`, ruff, format, mypy, `pytest -m "not integration"` (tests unitaires
  et de sécurité, sans réseau ni modèle) ; (2) gitleaks 8.30.1 sur **tout** l'historique Git (binaire
  officiel, empreinte SHA-256 vérifiée) et pip-audit 2.10.1 sur les dépendances verrouillées, extras
  compris. Les tests d'intégration demandent la pile Docker et les modèles : ils restent locaux
  (`make test-integration`). Correctifs appliqués à l'audit : `filelock` 4.2.4 → 4.6.1 et
  `opentelemetry-api` 1.45.1 → 1.46.1 (dépendances transitives). **Risque accepté** : `orjson` 3.13.0
  (via LangGraph et LangSmith) a quatre avis (PYSEC-2026-4403 à 4406) sans version corrigée publiée ;
  ils sont ignorés par identifiant seulement, tout nouvel avis fait échouer la CI. `torch` et
  `torchvision` (roues CPU `+cpu`) ne sont pas auditables par pip-audit.
- **Conséquence.** Le premier passage de la CI aura lieu au prochain envoi sur GitHub. gitleaks n'a pas
  pu être exécuté sur le poste (exécution d'un binaire téléchargé refusée) : son premier résultat sera
  celui de la CI.

## D-057 — Évaluation par ~150 scénarios contre l'API (V4, L4.5, 2026-12-15)

- **Contexte.** Le cahier des charges (§10) demande environ 150 scénarios répartis 40 / 30 / 20 / 20 /
  20 / 20 et des indicateurs de recherche, de réponse, de citations, d'outils, de sécurité, de latence et
  de ressources ; la feuille de route (L4.5) ajoute un juge LLM en complément et un rapport tiré
  seulement de `eval/reports/` et de MLflow.
- **Décision.** Les scénarios sont **générés** à partir de la vérité terrain (manifeste du corpus, index
  des photos, graine du serveur MCP) par `evaluation/scenarios.py`, avec leurs attentes écrites avant
  toute exécution : 40 questions textuelles, 30 photos et figures de panneau, 20 appels MCP, 20 cas de
  sources absentes, ambiguës, remplacées ou contradictoires, 20 cas de contrôle d'accès et de validation
  humaine (dont les sept parcours d'approbation), 20 injections (question, document, OCR, historique MCP,
  photo). Les questions à réponse connue n'utilisent que les modèles du découpage *test* (PC-750,
  CV-160). `evaluation/scenario_eval.py` les envoie à l'**API publique** avec les comptes de
  démonstration, comme l'interface ; un scénario est réussi si toutes ses vérifications passent
  (statut, élément attendu cité, citations affichables par l'utilisateur, aucune source interdite,
  valeur exacte, nombre exact d'appels MCP, historique, brouillon, avis, canaris, budgets, codes HTTP
  des parcours d'approbation). Un audit compte les tickets ouverts avant et après la série : l'écart doit
  égaler le nombre d'approbations. Les photos nettes sont aussi posées sans photo (comparaison
  multimodal / texte seul). Juge LLM optionnel (`--judge`, prompt `evidence_check` sur le texte des
  éléments cités, lu par l'API) refusé avec le modèle simulé. `RunMeta` expose les secondes GPU
  déclarées par le serveur de modèle. La mémoire est un relevé `docker stats` juste après la série
  (pas un pic). MLflow n'est pas une dépendance de l'application : `make mlflow-log` lance
  `uv run --with mlflow==3.18.0` et indexe les rapports dans `eval/mlflow.db` (non versionné). Le quota
  de 60 questions par heure est relevé pour la série seulement (`USER_REQUESTS_PER_HOUR`, variable
  d'environnement autorisée, toujours > 0).
- **Conséquence.** Le code et ses tests (dont un sous-ensemble exécuté de bout en bout contre l'API en
  mémoire) sont faits ; **aucun chiffre n'est publié** tant que la série n'a pas tourné sur la pile
  réelle. Le portable de développement a redémarré brutalement deux fois pendant le démarrage de la pile
  (journal Windows Kernel-Power 41, 15/12/2026 vers 11 h 53 et 12 h 00 ; un troisième redémarrage à
  10 h 26 sans Docker) : la série est donc lancée à la main (point 🧑 E), idéalement avec le
  VLM réel. Le juge utilise le même modèle que le système : c'est un complément, pas
  une preuve. Les vérifications automatiques ne mesurent ni la complétude ni le style des réponses.
