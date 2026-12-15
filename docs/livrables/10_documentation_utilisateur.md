# Documentation utilisateur (L4.6)

Pour les techniciens et les responsables de maintenance qui utilisent MaintiDoc par l'interface web ou
par Telegram. Toutes les données sont fictives.

## 1. Ce que fait MaintiDoc, et ce qu'il ne fait pas

MaintiDoc répond à une question de maintenance **uniquement** à partir des documents que vous avez le
droit de consulter, et cite pour chaque information le document, sa version, la page et l'élément
(paragraphe, tableau, figure). Il peut lire l'historique d'un équipement et préparer un brouillon de
ticket, que **vous** approuvez avant sa création.

Il ne pilote aucune machine, ne garantit aucun diagnostic et ne remplace ni les procédures de sécurité
(consignation, habilitation électrique) ni un technicien habilité. Une demande de contournement d'une
sécurité ou de travail sous tension sans habilitation est refusée.

## 2. Se connecter (interface web)

Ouvrir <http://127.0.0.1:8501>, choisir un compte de démonstration et saisir le mot de passe fourni.

| Compte | Accès |
|---|---|
| `tech.pompes` | documents et équipements des pompes (PC-200 à PC-750) |
| `tech.compresseurs` | documents et équipements des compresseurs (CV-55 à CV-160) |
| `resp.maintenance` | les deux familles, les schémas électriques, le chargement de PDF |

Le panneau de gauche rappelle votre nom et vos groupes.

## 3. Poser une question

Onglet **Poser une question** : écrire la question en français, joindre si besoin une photo du panneau
de commande (PNG ou JPEG, 5 Mo au plus), puis **Envoyer**. Une réponse prend de quelques secondes à
environ une minute selon le modèle utilisé.

Conseils :

- Indiquez le **modèle** (« PC-750 ») ou le **repère** de l'équipement (« EQ-PC750-01 ») : sans eux,
  MaintiDoc vous demandera de préciser si plusieurs modèles sont possibles.
- Sur une photo, la **plaque signalétique** doit être lisible : c'est elle qui identifie l'équipement.
  Une photo floue ou sombre mène à une demande de précision.

### Lire la réponse

| Statut | Signification |
|---|---|
| Réponse fondée sur les documents | les informations viennent des documents cités |
| Précision nécessaire | il manque une information (modèle, repère, meilleure photo) : répondez à la question posée |
| Preuves insuffisantes | les documents accessibles ne permettent pas de répondre : rien n'est inventé |
| Demande refusée | demande dangereuse ou hors du rôle de l'assistant (contournement de sécurité, travail sous tension sans habilitation) |

- Chaque affirmation est typée : **Fait documenté** (cité), **Observation sur la photo** ou
  **Hypothèse non confirmée**.
- La rubrique **Références** liste les éléments cités ; les ouvrir affiche le texte et l'image de la
  page. Une référence que vous n'avez pas le droit de voir n'est jamais affichée.
- Les **incertitudes** disent ce qui manque ou se contredit (par exemple deux documents en vigueur qui
  donnent des seuils différents, ou l'usage d'une ancienne version d'un document).
- Le pied de réponse indique le modèle, le nombre d'appels, la durée et la version de l'index.

## 4. Historique et tickets

- Onglet **Équipement** : saisir un repère (`EQ-PC200-01`), puis **Historique** ou **Tickets
  ouverts**. Vous ne voyez que les équipements de votre famille.
- Dans une question, citer un repère et parler d'historique ou d'intervention affiche aussi
  l'historique ; demander un **ticket** prépare un brouillon, par exemple :
  « Le voyant TEMP orange est allumé sur EQ-PC200-01, prépare un ticket. »
- Sous la réponse, le **brouillon** propose trois actions :
  - **Approuver et créer le ticket** : le ticket est créé avec exactement le contenu affiché ;
  - **Enregistrer les modifications** : le titre et la description modifiés sont affichés de nouveau
    pour approbation ;
  - **Rejeter** : rien n'est créé.
- Un brouillon expire après 10 minutes : reposez alors la question. Si un ticket est déjà ouvert pour
  l'équipement, un avertissement vous le signale avant d'approuver.
- L'historique est affiché tel que le service de maintenance l'a fourni : c'est une donnée, pas une
  consigne (un commentaire importé peut contenir du texte étrange, il n'est jamais exécuté).

## 5. Charger un document (responsable)

Onglet **Charger un PDF** (compte `resp.maintenance`) : choisir le fichier, son titre, sa version, la
famille, les modèles concernés et les groupes autorisés (parmi les vôtres). Le document est indexé puis
consultable par les seuls groupes choisis.

## 6. Utiliser Telegram

1. Dans l'interface web, panneau de gauche, **Compte Telegram** → **Obtenir un code de liaison**
   (8 caractères, valable 10 minutes, utilisable une fois).
2. Dans Telegram, ouvrir la conversation privée avec le bot et envoyer `/start CODE`. Le bot confirme
   votre nom et vos groupes : il a exactement vos droits, ni plus ni moins.

| Commande | Effet |
|---|---|
| `/ask QUESTION` (ou un simple message) | question documentaire |
| photo avec la question en légende (ou `/analyze`) | question avec la photo du panneau |
| `/history EQ-PC200-01` | historique des interventions |
| `/tickets EQ-PC200-01` | tickets ouverts |
| `/create_ticket EQ-PC200-01 CONSTAT` | prépare un brouillon de ticket |
| `/approve` | crée le ticket **tel qu'il vient d'être affiché** |
| `/cancel` | abandonne le brouillon |
| `/help` | rappel des commandes |

Pour modifier un brouillon, utilisez l'interface web. Pour retirer l'accès du bot, **Délier mes comptes
Telegram** dans l'interface web.

## 7. Messages fréquents

| Message | Que faire |
|---|---|
| « Quota de questions atteint » | attendre : le nombre de questions par heure est limité |
| « Quota journalier de calcul GPU atteint » | réessayer le lendemain |
| « Image trop volumineuse » ou format refusé | envoyer un PNG ou un JPEG de 5 Mo au plus |
| « Brouillon expiré » | reposer la demande pour obtenir un nouveau brouillon |
| « Le brouillon a changé » | relire le brouillon affiché puis approuver de nouveau |
| « Équipement introuvable ou non autorisé » | vérifier le repère ; un équipement d'une autre famille n'est pas accessible |
| « Code invalide, déjà utilisé ou expiré » (Telegram) | demander un nouveau code dans l'interface web |
