"""
UNCERTAINTY ENGINE — point 26.

Une probabilité seule ne suffit pas. Combine :
  - désaccord entre modèles (déjà calculé par l'Ensemble, agreement_ratio) ;
  - incertitude épistémique du modèle (dispersion des probabilités entre les votes
    individuels, pas seulement la moyenne) ;
  - stabilité de la prédiction (perturbation légère des features en entrée -> la
    classe prédite change-t-elle ?).

Le point critique du cahier des charges : une forte probabilité AVEC une forte
incertitude ne doit jamais être traitée comme un signal fiable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.ensemble.ensemble import EnsembleResult, ModelEnsemble


@dataclass
class UncertaintyReport:
    model_disagreement: float       # 1 - agreement_ratio
    proba_dispersion: float         # écart-type des probabilités de la classe gagnante entre modèles
    prediction_stability: float     # fraction des perturbations qui ne changent pas la classe prédite
    overall_uncertainty: float      # combinaison des trois, 0 = certain, 1 = très incertain
    reliable: bool                  # False si haute confiance ET haute incertitude


class UncertaintyEngine:
    def __init__(
        self,
        max_reliable_uncertainty: float = 0.4,
        stability_perturbation_std: float = 0.05,
        n_stability_checks: int = 20,
        high_confidence_threshold: float = 0.7,
    ):
        self.max_reliable_uncertainty = max_reliable_uncertainty
        self.stability_perturbation_std = stability_perturbation_std
        self.n_stability_checks = n_stability_checks
        self.high_confidence_threshold = high_confidence_threshold

    def _proba_dispersion(self, ensemble_result: EnsembleResult) -> float:
        winning_class = ensemble_result.predicted_class
        per_model_proba = [v.proba[winning_class] for v in ensemble_result.votes]
        return float(np.std(per_model_proba)) if len(per_model_proba) > 1 else 0.0

    def _stability(self, ensemble: ModelEnsemble, X_last_row: pd.DataFrame, reference_class: str, seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        stable_count = 0
        numeric_cols = X_last_row.select_dtypes(include=[np.number]).columns

        for _ in range(self.n_stability_checks):
            perturbed = X_last_row.copy()
            noise = rng.normal(0, self.stability_perturbation_std, size=len(numeric_cols))
            # perturbation relative à l'échelle de la feature, avec un plancher absolu
            # pour ne pas devenir nulle quand la valeur est proche de zéro (cas fréquent
            # pour des features de type "retour" ou "momentum").
            scale = np.maximum(np.abs(perturbed[numeric_cols].values), 1.0)
            perturbed[numeric_cols] = perturbed[numeric_cols].values + noise * scale
            result = ensemble.predict(perturbed)
            if result.predicted_class == reference_class:
                stable_count += 1

        return stable_count / self.n_stability_checks

    def evaluate(
        self, ensemble: ModelEnsemble, ensemble_result: EnsembleResult, X_last_row: pd.DataFrame
    ) -> UncertaintyReport:
        disagreement = 1.0 - ensemble_result.agreement_ratio
        dispersion = self._proba_dispersion(ensemble_result)
        stability = self._stability(ensemble, X_last_row, ensemble_result.predicted_class)
        instability = 1.0 - stability

        # Combinaison "au moins un signal fort suffit à alerter" plutôt qu'une moyenne
        # pondérée classique : avec un seul modèle par exemple, le désaccord et la
        # dispersion sont structurellement nuls (rien à comparer), et une moyenne
        # masquerait une forte instabilité isolée. On prend donc le maximum normalisé
        # des trois signaux — n'importe lequel des trois suffit à qualifier le
        # système d'incertain, ce qui est le comportement prudent recherché ici.
        overall = max(disagreement, min(1.0, dispersion * 3), instability)
        overall = float(np.clip(overall, 0.0, 1.0))

        top_confidence = ensemble_result.proba[ensemble_result.predicted_class]
        # le cas critique du cahier des charges : forte confiance + forte incertitude = pas fiable
        high_confidence_but_uncertain = top_confidence >= self.high_confidence_threshold and overall > self.max_reliable_uncertainty
        reliable = overall <= self.max_reliable_uncertainty and not high_confidence_but_uncertain

        return UncertaintyReport(
            model_disagreement=round(disagreement, 4),
            proba_dispersion=round(dispersion, 4),
            prediction_stability=round(stability, 4),
            overall_uncertainty=round(overall, 4),
            reliable=reliable,
        )
