# AI Trading Intelligence System

Plateforme de **recherche et d'analyse** de marché basée sur l'IA — PAS un bot qui exécute
des trades réels. Le trading réel est désactivé par défaut et ne pourra être activé
qu'après backtest → walk-forward → out-of-sample → paper trading validés.

## Règle fondamentale du projet

> Aucune métrique n'est affichée avant d'avoir été mesurée sur des données que le modèle
> n'a jamais vues à l'entraînement. Un résultat de 67 % s'affiche comme 67 %, jamais maquillé
> en 95 %. Quand l'incertitude est trop grande : `PAS DE SIGNAL`.

## Pipeline cible

```
DONNÉES TEMPS RÉEL → DATA ENGINE → NETTOYAGE/VALIDATION → FEATURE ENGINEERING
→ MULTI-TIMEFRAME → RÉGIME DE MARCHÉ → ENSEMBLE DE MODÈLES → META-MODEL
→ CRITIC ENGINE → CALIBRATION → RISK ENGINE → SIGNAL / PAS DE SIGNAL
→ BACKTEST / WALK-FORWARD / PAPER TRADING → MONITORING
```

## État d'avancement (ce livrable)

Ce premier livrable couvre les étapes **1 à 6** du plan en 18 étapes :

| # | Étape | Statut |
|---|-------|--------|
| 1 | Architecture complète | ✅ ce document |
| 2 | Structure des dossiers | ✅ `backend/`, `frontend/`, `tests/` |
| 3 | Choix des technologies | ✅ voir ci-dessous |
| 4 | Installation | ✅ `docker-compose.yml` + `requirements.txt` |
| 5 | Base de données | ✅ `backend/database/` (modèles + connexion) |
| 6 | Récupération des données | ✅ `backend/data/data_engine.py` |
| 7+ | Feature engineering, modèles, ensemble, critic, risk, backtest, walk-forward, paper trading, dashboard, tests, monitoring, doc | 🔜 prochains livrables |

## Stack technique

- **Python 3.11**, FastAPI (API), asyncio
- **TimescaleDB** (extension PostgreSQL) pour les séries temporelles OHLCV
- **Redis** pour le cache / pub-sub temps réel
- **ccxt** pour la récupération de données OHLCV multi-exchanges (WebSocket + REST)
- **XGBoost / LightGBM** pour les modèles tabulaires (étape 8+)
- **PyTorch** réservé aux modèles séquentiels, seulement si justifié par des tests comparatifs
- **MLflow** pour le versioning des modèles (étape 17)
- **Docker Compose** pour l'orchestration locale

Justification : TimescaleDB plutôt qu'une base "vanilla" parce que les requêtes OHLCV
multi-timeframe (agrégation, downsampling) sont son cas d'usage natif. ccxt plutôt qu'une
API propriétaire parce qu'il normalise l'accès à des dizaines d'exchanges sans verrouillage
fournisseur.

## Installation

```bash
cd ai-trading-system
cp .env.example .env          # ajuste les variables si besoin
docker compose up -d          # lance TimescaleDB + Redis
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
python -m backend.database.db init      # crée les tables
python -m backend.data.data_engine      # test de récupération de données (dry-run, aucune clé requise)
```

## Dashboard (interface visuelle réelle, connectée au backend)

```bash
pip install -r backend/requirements.txt --break-system-packages
uvicorn backend.api.main:app --reload --port 8000
# puis ouvrir http://localhost:8000 dans un navigateur
```

Le serveur tourne par défaut en **mode démo** : marché synthétique généré localement
(aucune donnée réelle, aucune clé API requise), mais le pipeline de décision qui
tourne dessus est le VRAI pipeline (features, ensemble, régime, critic, meta-model,
risk, incertitude, entrée/sortie, paper trading, monitoring, kill switch) — pas des
valeurs figées. Le bandeau du dashboard le rappelle explicitement.

Pour brancher des données de marché réelles : remplacer `DemoEngine._advance()`
dans `backend/api/main.py` par un appel à `DataEngine.fetch_ohlcv()` rafraîchi
(le commentaire dans le code indique exactement où).

## Installation et entraînement réel (XGBoost/LightGBM)

```bash
bash scripts/install.sh                    # installe les dépendances + vérifie les versions
python3 scripts/verify_ml_versions.py      # vérifie xgboost/lightgbm/mlflow/etc. individuellement
python3 -m backend.database.db init        # crée les tables

# Entraînement réel sur données de marché (nécessite le réseau)
python3 scripts/train_models.py --symbol BTC/USDT --timeframe 15m --limit 5000 --model xgboost

# Pipeline complet : données réelles -> ... -> monitoring
python3 scripts/run_full_pipeline.py --symbol BTC/USDT --timeframe 15m --limit 5000 --model xgboost
```

## Audit anti-fuite de données

```bash
python3 -c "from backend.validation.leakage_audit import run_full_leakage_audit; print(run_full_leakage_audit().summary())"
```



```bash
# 1. Vérifie que Postgres/TimescaleDB et Redis tournent
docker compose ps

# 2. Crée les tables
python -m backend.database.db init

# 3. Récupère un échantillon de données publiques (marché spot, pas de clé API nécessaire)
python -m backend.data.data_engine --symbol BTC/USDT --timeframes 1m,15m,1h --limit 200

# 4. Lance les tests unitaires du data engine
pytest tests/unit -v
```

Aucune fonction de trading réel n'est câblée à ce stade — uniquement lecture de données
publiques en `paper`/`dry-run`.
