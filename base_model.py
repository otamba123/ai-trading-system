"""
Interface commune à tous les modèles du système (point 4 et 8 du cahier des charges).
Chaque modèle a un rôle précis (tendance, momentum, volatilité, retournement, régime,
anomalie) mais partage la même interface pour être utilisable par l'Ensemble et le Meta-Model.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Contrat minimal : fit / predict_proba / save / load.
    predict_proba doit toujours retourner les probabilités dans l'ordre
    des classes définies par CLASSES = ("baisse", "neutre", "hausse")."""

    CLASSES = ("baisse", "neutre", "hausse")

    def __init__(self, name: str, role: str):
        self.name = name          # ex "trend_xgb"
        self.role = role          # ex "tendance", "momentum", "volatilité", "retournement", "regime", "anomalie"
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne un array (n_samples, 3) dans l'ordre CLASSES, valeurs sommant à 1."""
        ...

    def save(self, directory: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError(f"Modèle '{self.name}' non entraîné : sauvegarde refusée.")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "BaseModel":
        return joblib.load(path)
