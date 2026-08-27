"""
CONCEPT DRIFT DETECTION — point 24.

Contrairement au data drift (distribution des features), le concept drift détecte
un changement dans la RELATION features -> résultat : le modèle reçoit des données
"normales" mais se trompe de plus en plus. Approche : comparer l'accuracy glissante
récente à l'accuracy de référence (mesurée sur le holdout de validation initial)
via un test binomial simple — pas besoin d'un ADWIN complexe pour un système qui
se veut interprétable et auditable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ConceptDriftReport:
    reference_accuracy: float
    recent_accuracy: float
    n_recent_samples: int
    p_value: float
    drift_detected: bool
    confidence_reduction_factor: float  # à appliquer aux probabilités si drift suspecté
    message: str


class ConceptDriftDetector:
    def __init__(self, reference_accuracy: float, significance_level: float = 0.01, min_samples: int = 30):
        self.reference_accuracy = reference_accuracy
        self.significance_level = significance_level
        self.min_samples = min_samples

    def check(self, recent_outcomes: list[bool]) -> ConceptDriftReport:
        """
        recent_outcomes : liste de bool (prédiction correcte ou non) sur la fenêtre
        récente. Test binomial unilatéral : la performance récente est-elle
        significativement INFÉRIEURE à la référence (jamais l'inverse — une
        amélioration ne déclenche pas d'alerte, ce n'est pas symétrique par design).
        """
        n = len(recent_outcomes)
        if n < self.min_samples:
            return ConceptDriftReport(
                reference_accuracy=self.reference_accuracy,
                recent_accuracy=float(np.mean(recent_outcomes)) if n else 0.0,
                n_recent_samples=n,
                p_value=1.0,
                drift_detected=False,
                confidence_reduction_factor=1.0,
                message=f"Échantillon insuffisant ({n} < {self.min_samples}) pour statuer sur un drift.",
            )

        n_correct = int(np.sum(recent_outcomes))
        recent_accuracy = n_correct / n

        # Test binomial exact : P(X <= n_correct | n, p=reference_accuracy)
        result = stats.binomtest(n_correct, n, self.reference_accuracy, alternative="less")
        p_value = float(result.pvalue)
        drift_detected = bool(p_value < self.significance_level)

        if drift_detected:
            gap = max(0.0, self.reference_accuracy - recent_accuracy)
            confidence_reduction = max(0.3, 1.0 - gap * 2)  # réduction proportionnelle, jamais sous 0.3
            message = (
                f"Concept drift détecté : accuracy récente ({recent_accuracy:.1%}) significativement "
                f"sous la référence ({self.reference_accuracy:.1%}), p={p_value:.4f}."
            )
        else:
            confidence_reduction = 1.0
            message = "Aucun concept drift statistiquement significatif détecté."

        return ConceptDriftReport(
            reference_accuracy=self.reference_accuracy,
            recent_accuracy=round(recent_accuracy, 4),
            n_recent_samples=n,
            p_value=round(float(p_value), 6),
            drift_detected=drift_detected,
            confidence_reduction_factor=round(confidence_reduction, 3),
            message=message,
        )
