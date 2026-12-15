# Fiche de limites (L4.6)

Ce que MaintiDoc ne fait pas, ce qu'il fait mal ou sous conditions, et les risques connus. À lire avant
toute démonstration ou réutilisation. État au 15/12/2026.

## 1. Limites d'usage (par conception)

- Aide **documentaire** seulement : aucun pilotage de machine, aucun diagnostic garanti ; ne remplace ni
  les procédures de sécurité (consignation, habilitation électrique) ni un technicien habilité.
- Répond **uniquement** à partir des documents autorisés de l'utilisateur : une information absente du
  corpus donne « preuves insuffisantes », jamais une réponse de culture générale.
- Aucun pourcentage de confiance : la réponse dit quelles preuves sont présentes et lesquelles manquent.
- Un ticket n'est jamais créé sans l'approbation explicite de son contenu exact ; il n'existe ni
  modification ni clôture de ticket après création.
- Français seulement ; données **entièrement fictives** (corpus de 38 PDF, 120 photos, 16 équipements,
  3 comptes de démonstration partageant un mot de passe).

## 2. Qualité des réponses

- Sur le poste sans GPU, le modèle par défaut est **simulé** : il reprend le premier passage retrouvé et
  ne lit pas les photos (toute photo mène à une demande de précision). La qualité réelle dépend du VLM
  branché (Qwen2.5-VL-7B sur Kaggle, ou Ollama) ; la session Kaggle est limitée dans le temps et passe
  par un tunnel.
- **Aucun chiffre de qualité de bout en bout n'est encore publié** : la série de 150 scénarios est prête
  mais n'a pas tourné sur la pile réelle (07_evaluation_v4.md). Seules les métriques de recherche sur le
  découpage *val* sont mesurées (02_rapport_tests_v1.md).
- Le reranker adapté (V2) n'est pas encore entraîné : son effet est inconnu et sera rapporté tel quel,
  même nul ou négatif (06_finetuning_v2.md).
- Le seuil de pertinence est calibré sur un corpus fictif homogène ; il n'est pas transposable sans
  recalibrage à une vraie documentation.
- Les contradictions entre deux documents en vigueur et l'usage d'une version remplacée sont signalés
  par le modèle (consigne du prompt), pas par une règle déterministe : un modèle faible peut les taire.
- La complétude et le style des réponses ne sont pas mesurés automatiquement ; le juge LLM utilise le
  même modèle que le système.

## 3. Photos et documents

- L'équipement n'est identifié que par une **plaque signalétique lisible** ; deux modèles d'aspect
  proche ne sont jamais départagés par la seule ressemblance. Photos floues, sombres, en contre-jour ou
  plaque masquée → demande de précision.
- Photos : PNG ou JPEG, 5 Mo au plus, réduites à 1 024 px de côté ; 3 images au plus par appel au modèle.
- PDF chargés : 15 Mo et 80 pages au plus ; la qualité dépend de la structure du PDF. Les pages
  numérisées passent par l'OCR Tesseract (`fra`), moins fiable sur l'écriture manuscrite et les
  tableaux. Les descriptions de figures ne sont générées qu'avec un VLM réel.

## 4. Sécurité

- Les garde-fous contre l'injection sont **déterministes** (blocs de données délimités, canaris, contrôle
  des citations, des repères et des brouillons). Une injection qui ne recopie ni canari ni source
  interdite peut encore orienter le contenu d'une réponse ; elle ne peut ni élargir les droits, ni créer
  de ticket, ni appeler un autre hôte.
- Jetons d'accès JWT sans révocation avant expiration (1 heure). Le bot obtient des jetons de 5 minutes.
- Une **clé de bot compromise** permet d'agir au nom des comptes Telegram déjà liés (jamais des
  autres) ; la déliaison se fait depuis l'interface web.
- Avec Telegram, les questions, réponses et photos transitent par les serveurs de Telegram : acceptable
  pour des données fictives, à proscrire pour des documents réels sans accord de l'entreprise.
- Secrets dans `.env` en clair sur le poste (jamais dans Git) ; pas de TLS : tous les ports sont liés à
  `127.0.0.1`, la pile n'est pas prévue pour un réseau ouvert.
- Dépendance `orjson` 3.13.0 avec quatre avis de sécurité sans correctif publié (risque accepté, D-056).
- gitleaks n'a pas encore tourné : premier résultat à la première exécution de la CI.

## 5. Exploitation et ressources

- Quotas (questions par heure, secondes GPU par jour) **en mémoire** dans un seul processus d'API : ils
  repartent de zéro à chaque redémarrage de l'API.
- Les brouillons en attente du bot sont en mémoire : un redémarrage du bot oblige à reposer la demande.
  Les brouillons web expirent après 10 minutes ; les checkpoints chiffrés sont purgés après 30 jours.
- L'API charge BGE-M3, l'encodeur texte CLIP et le reranker (jusqu'à 6 Go). Sur le portable de
  développement (14 Go), le démarrage de la pile complète a provoqué deux redémarrages brutaux de
  Windows le 15/12/2026 : fermer les autres applications, ou passer `RERANKER=none`.
- Latence sur CPU : de quelques secondes à environ une minute selon le modèle ; budget de 60 s de
  traitement automatique par requête, au-delà la réponse est « preuves insuffisantes ».
- Le serveur MCP est une démonstration (SQLite locale, trois outils) ; la base n'est pas sauvegardée.
- Journaux limités aux métadonnées : diagnostiquer une réponse demande `LOG_CONTENT=true`
  temporairement (désactivé par défaut).
