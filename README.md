# MaintiDoc

Assistant documentaire multimodal et agentique pour la maintenance (projet intégrateur d'IA générative
multimodale, EMSI).

> Projet en cours de construction. Le README complet (installation, commandes, architecture, étapes
> Kaggle, reproductibilité) sera rédigé en phase P14. L'avancement est suivi dans `docs/PLAN.md`.

## Démarrage rapide (provisoire)

```bash
uv sync          # crée l'environnement Python 3.11 avec les dépendances figées
make test        # tests unitaires et de sécurité (sans réseau ni GPU)
make lint        # ruff + mypy
```

Le cahier des charges (`docs/brief.pdf`) n'est pas versionné : il doit être copié localement.
