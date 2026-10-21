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
