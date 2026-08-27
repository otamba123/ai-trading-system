"""
OUT-OF-DISTRIBUTION DETECTION — point 25.

Détecte une situation que les modèles n'ont pratiquement jamais rencontrée à
l'entraînement, via la distance de Mahalanobis (tient compte des corrélations
entre features, contrairement à un simple z-score par colonne). Une distance
élevée -> la situation actuelle est loin du nuage de points d'entraînement ->
PAS DE SIGNAL, quelle que soit la confiance affichée par les modèles.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class OODReport:
    mahalanobis_distance: float
    percentile_in_training: float  # où se situe cette distance parmi les distances d'entraînement
    is_out_of_distribution: bool
    threshold_percentile: float


class OODDetector:
    def __init__(self, ood_percentile_threshold: float = 0.99):
        self.ood_percentile_threshold = ood_percentile_threshold
        self._mean: np.ndarray | None = None
        self._inv_cov: np.ndarray | None = None
        self._training_distances: np.ndarray | None = None
        self._feature_names: list[str] | None = None

    def fit(self, training_features: pd.DataFrame) -> "OODDetector":
        self._feature_names = list(training_features.columns)
        X = training_features.values
        self._mean = X.mean(axis=0)

        cov = np.cov(X, rowvar=False)
        # régularisation légère pour éviter une matrice singulière (features corrélées/constantes)
        cov += np.eye(cov.shape[0]) * 1e-6
        self._inv_cov = np.linalg.inv(cov)

        self._training_distances = np.array(
            [self._mahalanobis(X[i]) for i in range(len(X))]
        )
        return self

    def _mahalanobis(self, x: np.ndarray) -> float:
        diff = x - self._mean
        return float(np.sqrt(diff @ self._inv_cov @ diff.T))

    def check(self, current_features: pd.Series) -> OODReport:
        if self._mean is None:
            raise RuntimeError("OODDetector non entraîné — appeler fit() d'abord.")

        x = current_features[self._feature_names].values.astype(float)
        distance = self._mahalanobis(x)
        percentile = float((self._training_distances < distance).mean())

        return OODReport(
            mahalanobis_distance=round(distance, 4),
            percentile_in_training=round(percentile, 4),
            is_out_of_distribution=bool(percentile >= self.ood_percentile_threshold),
            threshold_percentile=self.ood_percentile_threshold,
        )
