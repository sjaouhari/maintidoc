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
