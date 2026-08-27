"""
DATA DRIFT DETECTION — point 23.

Détecte quand les nouvelles données deviennent statistiquement différentes des
données d'entraînement, via le Population Stability Index (PSI) — standard de
l'industrie, interprétable (règles de seuil connues) plutôt qu'une boîte noire.

PSI < 0.1  : pas de drift significatif
0.1 <= PSI < 0.25 : drift modéré -> MODEL_WARNING
PSI >= 0.25 : drift important -> MODEL_WARNING -> NO_SIGNAL (point 23)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class DriftReport:
    feature_psi: dict = field(default_factory=dict)
    max_psi: float = 0.0
    most_drifted_feature: str | None = None
    severity: str = "aucun"  # "aucun" / "modere" / "important"
    action: str = "OK"       # "OK" / "MODEL_WARNING" / "MODEL_WARNING_NO_SIGNAL"


def _psi_for_series(reference: pd.Series, current: pd.Series, n_bins: int = 10) -> float:
    reference = reference.dropna()
    current = current.dropna()
    if len(reference) < 30 or len(current) < 30:
        return 0.0  # échantillon trop petit pour un PSI fiable — pas de fausse alerte

    bin_edges = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-4, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-4, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


class DataDriftDetector:
    def __init__(self, moderate_threshold: float = 0.1, severe_threshold: float = 0.25):
        self.moderate_threshold = moderate_threshold
        self.severe_threshold = severe_threshold
        self._reference: pd.DataFrame | None = None

    def set_reference(self, reference_features: pd.DataFrame) -> None:
        """Référence = distribution des features au moment de l'entraînement du modèle
        actuellement en production (jamais mise à jour silencieusement)."""
        self._reference = reference_features.copy()

    def detect(self, current_features: pd.DataFrame) -> DriftReport:
        if self._reference is None:
            raise RuntimeError("Aucune référence définie — appeler set_reference() d'abord.")

        common_cols = [c for c in self._reference.columns if c in current_features.columns]
        psi_by_feature = {
            col: round(_psi_for_series(self._reference[col], current_features[col]), 4) for col in common_cols
        }

        max_psi = max(psi_by_feature.values()) if psi_by_feature else 0.0
        worst_feature = max(psi_by_feature, key=psi_by_feature.get) if psi_by_feature else None

        if max_psi >= self.severe_threshold:
            severity, action = "important", "MODEL_WARNING_NO_SIGNAL"
        elif max_psi >= self.moderate_threshold:
            severity, action = "modere", "MODEL_WARNING"
        else:
            severity, action = "aucun", "OK"

        return DriftReport(
            feature_psi=psi_by_feature,
            max_psi=round(max_psi, 4),
            most_drifted_feature=worst_feature,
            severity=severity,
            action=action,
        )
