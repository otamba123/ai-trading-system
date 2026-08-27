"""
Entraînement temporel strict — point 8 et 13 (anti-surapprentissage) du cahier des charges.

Règles non négociables appliquées ici :
  - AUCUN shuffle aléatoire : le split est purement chronologique.
  - Une marge ("embargo") est retirée entre train et test pour éviter qu'une fenêtre
    glissante à cheval sur la frontière ne fasse fuiter de l'information.
  - Les métriques ne sont calculées QUE sur le holdout (données jamais vues à l'entraînement).
  - Rien n'est affiché comme "performant" avant d'avoir été mesuré ainsi.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from backend.models.base_model import BaseModel


@dataclass
class TemporalSplit:
    train_index: pd.Index
    test_index: pd.Index


def temporal_train_test_split(
    X: pd.DataFrame, test_size: float = 0.2, embargo: int = 10
) -> TemporalSplit:
    """
    Découpe purement chronologique (jamais de shuffle). `embargo` retire un nombre
    de lignes à la frontière train/test pour éviter qu'une feature à fenêtre glissante
    (ex. rolling(50)) ne partage de l'information entre les deux ensembles.
    """
    if not X.index.is_monotonic_increasing:
        raise ValueError("X doit être trié chronologiquement avant le split.")

    n = len(X)
    split_point = int(n * (1 - test_size))
    train_index = X.index[: max(0, split_point - embargo)]
    test_index = X.index[split_point:]
    if len(train_index) == 0 or len(test_index) == 0:
        raise ValueError("Split invalide : train ou test vide. Vérifie test_size/embargo vs taille des données.")
    return TemporalSplit(train_index=train_index, test_index=test_index)


@dataclass
class EvaluationReport:
    model_name: str
    n_train: int
    n_test: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    per_class_support: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def evaluate_on_holdout(model: BaseModel, X_test: pd.DataFrame, y_test: pd.Series) -> EvaluationReport:
    """Calcule les métriques UNIQUEMENT sur des données que le modèle n'a jamais vues
    à l'entraînement. C'est la seule mesure de performance jugée valide dans ce système."""
    proba = model.predict_proba(X_test)
    pred_idx = np.argmax(proba, axis=1)
    y_pred = pd.Series([model.CLASSES[i] for i in pred_idx], index=X_test.index)

    warnings: list[str] = []
    support = y_test.value_counts().to_dict()
    for cls in model.CLASSES:
        if support.get(cls, 0) < 20:
            warnings.append(
                f"Classe '{cls}' sous-représentée dans le holdout ({support.get(cls, 0)} exemples) "
                f"— métrique peu fiable statistiquement pour cette classe."
            )

    return EvaluationReport(
        model_name=model.name,
        n_train=0,  # rempli par l'appelant qui connaît le split
        n_test=len(X_test),
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, average="macro", zero_division=0),
        recall=recall_score(y_test, y_pred, average="macro", zero_division=0),
        f1=f1_score(y_test, y_pred, average="macro", zero_division=0),
        per_class_support=support,
        warnings=warnings,
    )


def train_and_evaluate(
    model: BaseModel, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, embargo: int = 10
) -> tuple[BaseModel, EvaluationReport]:
    """Pipeline complet : split chronologique -> fit sur train -> mesure sur test
    jamais vu. Ne jamais appeler evaluate sur les données de train."""
    combined = pd.concat([X, y.rename("__target__")], axis=1).dropna()
    X_clean, y_clean = combined.drop(columns="__target__"), combined["__target__"]

    split = temporal_train_test_split(X_clean, test_size=test_size, embargo=embargo)
    X_train, y_train = X_clean.loc[split.train_index], y_clean.loc[split.train_index]
    X_test, y_test = X_clean.loc[split.test_index], y_clean.loc[split.test_index]

    model.fit(X_train, y_train)
    report = evaluate_on_holdout(model, X_test, y_test)
    report.n_train = len(X_train)
    return model, report
