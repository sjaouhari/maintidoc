# Évaluation de la recherche — ensemble val

Index `a5b2a12cbbdc59a4`, corpus `ffab0d4b8f41553e`, encodeur texte `BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181`.

| Reranker | Condition | Requêtes | Recall@5 | nDCG@5 | MRR@10 |
|---|---|---|---|---|---|
| none | with_model_filter | 61 | 0.8306 | 0.2793 | 0.2972 |
| none | no_model_filter | 61 | 0.5929 | 0.2659 | 0.4617 |
| base | with_model_filter | 61 | 0.888 | 0.7297 | 0.7801 |
| base | no_model_filter | 61 | 0.918 | 0.64 | 0.9836 |

## Seuil suggéré (none)

```
{"threshold": null, "reason": "pas assez d'exemples"}
```

## Les 10 requêtes les moins bien servies (none, sans filtre de modèle)

- `alarm/PC-500/A01` — nDCG@5 0.0, MRR@10 0.0 : Sur la PC-500, le voyant orange TEMP est allumé en continu : qu'est-ce que cela indique ?
- `alarm/PC-500/A04` — nDCG@5 0.0, MRR@10 0.0 : Sur la PC-500, le voyant bleu NIVEAU est allumé en continu : qu'est-ce que cela indique ?
- `electrical/CV-110/contacteur` — nDCG@5 0.0, MRR@10 0.1 : Schéma électrique du CV-110 : quelle est la valeur de « Contacteurs KM1, KM2, KM3 » ?
- `electrical/PC-500/contacteur` — nDCG@5 0.0, MRR@10 0.1 : Schéma électrique de la PC-500 : quelle est la valeur de « Contacteur KM1 » ?
- `alarm/CV-110/A02` — nDCG@5 0.0, MRR@10 0.1111 : Sur le CV-110, le voyant orange TEMP est clignotant : qu'est-ce que cela indique ?
- `alarm/PC-500/A03` — nDCG@5 0.0, MRR@10 0.1111 : Sur la PC-500, le voyant jaune PRESSION est allumé en continu : qu'est-ce que cela indique ?
- `alarm/CV-110/A01` — nDCG@5 0.0, MRR@10 0.125 : Sur le CV-110, le voyant orange TEMP est allumé en continu : qu'est-ce que cela indique ?
- `alarm/CV-110/A04` — nDCG@5 0.0, MRR@10 0.125 : Sur le CV-110, le voyant blanc FILTRE est allumé en continu : qu'est-ce que cela indique ?
- `alarm/PC-500/A05` — nDCG@5 0.0, MRR@10 0.125 : Sur la PC-500, le voyant rouge DÉFAUT est allumé en continu : qu'est-ce que cela indique ?
- `electrical/CV-110/section_cable` — nDCG@5 0.0, MRR@10 0.125 : Schéma électrique du CV-110 : quelle est la valeur de « Section des câbles d'alimentation » ?

## Seuil suggéré (base)

```
{"threshold": 0.5547, "kept_answerable": 1.0, "rejected_unanswerable": 1.0, "positive_top1_median": 0.9969, "negative_top1_median": 0.0132}
```

## Les 10 requêtes les moins bien servies (base, sans filtre de modèle)

- `alarm/CV-110/A06` — nDCG@5 0.4367, MRR@10 1.0 : Sur le CV-110, le voyant rouge DÉFAUT est allumé en continu : qu'est-ce que cela indique ?
- `alarm/PC-500/A05` — nDCG@5 0.4367, MRR@10 1.0 : Sur la PC-500, le voyant rouge DÉFAUT est allumé en continu : qu'est-ce que cela indique ?
- `alarm/PC-500/A06` — nDCG@5 0.4367, MRR@10 1.0 : Sur la PC-500, le voyant rouge DÉFAUT est clignotant : qu'est-ce que cela indique ?
- `procedure/CV-110/vidange_huile/param` — nDCG@5 0.5065, MRR@10 1.0 : Pour « Vidange de l'huile et remplacement du filtre à huile » sur le CV-110, quelle est la valeur de « Volume d'huile à remettre » ?
- `procedure/PC-500/lubrification/param` — nDCG@5 0.5065, MRR@10 1.0 : Pour « Lubrification des roulements » sur la PC-500, quelle est la valeur de « Quantité de graisse par palier » ?
- `spec/CV-110/pression_service` — nDCG@5 0.5065, MRR@10 1.0 : Pression de service du CV-110 ?
- `spec/PC-500/pression_max` — nDCG@5 0.5065, MRR@10 1.0 : Pression maximale de service de la PC-500 ?
- `spec/PC-500/temperature_fluide_max` — nDCG@5 0.5065, MRR@10 1.0 : Température maximale du fluide pompé de la PC-500 ?
- `alarm/PC-500/A04` — nDCG@5 0.5212, MRR@10 1.0 : Sur la PC-500, le voyant bleu NIVEAU est allumé en continu : qu'est-ce que cela indique ?
- `alarm/CV-110/A02` — nDCG@5 0.5308, MRR@10 1.0 : Sur le CV-110, le voyant orange TEMP est clignotant : qu'est-ce que cela indique ?
