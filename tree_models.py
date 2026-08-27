"""
Modèles tabulaires — point 4 et 8 du cahier des charges.

Import paresseux de xgboost/lightgbm : le module se charge même si ces libs ne sont
pas installées dans l'environnement courant (utile pour les tests d'intégration qui
ne portent pas sur l'entraînement lui-même), l'erreur explicite n'apparaît qu'à
l'instanciation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.models.base_model import BaseModel


class XGBoostModel(BaseModel):
    def __init__(self, name: str, role: str, **xgb_params):
        super().__init__(name, role)
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "xgboost n'est pas installé. `pip install -r backend/requirements.txt`."
            ) from exc
        self._xgb = xgb
        default_params = dict(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            n_jobs=-1,
        )
        default_params.update(xgb_params)
        self.model = xgb.XGBClassifier(**default_params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostModel":
        y_encoded = y.map({c: i for i, c in enumerate(self.CLASSES)})
        self.model.fit(X, y_encoded)
        self.is_fitted = True
        self.feature_names_ = list(X.columns)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Modèle '{self.name}' non entraîné.")
        return self.model.predict_proba(X)


class LightGBMModel(BaseModel):
    def __init__(self, name: str, role: str, **lgbm_params):
        super().__init__(name, role)
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm n'est pas installé. `pip install -r backend/requirements.txt`."
            ) from exc
        self._lgb = lgb
        default_params = dict(
            n_estimators=300,
            max_depth=-1,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multiclass",
            num_class=3,
            n_jobs=-1,
            verbose=-1,
        )
        default_params.update(lgbm_params)
        self.model = lgb.LGBMClassifier(**default_params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMModel":
        y_encoded = y.map({c: i for i, c in enumerate(self.CLASSES)})
        self.model.fit(X, y_encoded)
        self.is_fitted = True
        self.feature_names_ = list(X.columns)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Modèle '{self.name}' non entraîné.")
        return self.model.predict_proba(X)
