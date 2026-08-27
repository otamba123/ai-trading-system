"""
CALIBRATION DES PROBABILITÉS — point 10 du cahier des charges.

Une probabilité de 74 % n'a de sens que si, empiriquement, parmi toutes les
prédictions où le système a annoncé ~74 %, environ 74 % se sont réalisées.
Ce module :
  1. calibre les probabilités brutes d'un modèle (Platt scaling / isotonic regression) ;
  2. VÉRIFIE statistiquement la calibration a posteriori (jamais supposée bonne par défaut).

Vérification = Brier score + ECE (Expected Calibration Error) + données de fiabilité
par bin, calculés sur un jeu de données jamais utilisé pour calibrer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression


@dataclass
class CalibrationReport:
    brier_score: float          # 0 = parfait, 0.33 ≈ niveau du hasard sur 3 classes équiprobables
    expected_calibration_error: float  # ECE : plus bas = mieux calibré
    n_samples: int
    reliability_bins: list[dict] = field(default_factory=list)  # pour tracer un diagramme de fiabilité
    is_well_calibrated: bool = False  # verdict explicite, pas une supposition


class ProbabilityCalibrator:
    """
    Calibre les probabilités d'un modèle déjà entraîné, one-vs-rest par classe
    (isotonic regression — plus robuste que Platt scaling quand on a suffisamment
    de données, ce qui est le cas typique en trading haute fréquence).
    """

    def __init__(self, classes: tuple[str, ...] = ("baisse", "neutre", "hausse")):
        self.classes = classes
        self._calibrators: dict[str, IsotonicRegression] = {}
        self.is_fitted = False

    def fit(self, raw_proba: np.ndarray, y_true: pd.Series) -> "ProbabilityCalibrator":
        """
        raw_proba : (n_samples, n_classes) probabilités brutes du modèle, dans l'ordre `self.classes`.
        y_true : labels réels correspondants (données de CALIBRATION, distinctes du train du modèle
                 ET du holdout final utilisé pour l'évaluation — 3 ensembles séparés).
        """
        for i, cls in enumerate(self.classes):
            binary_target = (y_true == cls).astype(int).values
            calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            calibrator.fit(raw_proba[:, i], binary_target)
            self._calibrators[cls] = calibrator
        self.is_fitted = True
        return self

    def transform(self, raw_proba: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Calibrateur non entraîné.")
        calibrated = np.zeros_like(raw_proba)
        for i, cls in enumerate(self.classes):
            calibrated[:, i] = self._calibrators[cls].transform(raw_proba[:, i])
        # renormalisation pour sommer à 1 (l'isotonic par classe ne le garantit pas)
        row_sums = calibrated.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return calibrated / row_sums


def brier_score(proba: np.ndarray, y_true: pd.Series, classes: tuple[str, ...]) -> float:
    """Brier score multi-classe : moyenne des erreurs quadratiques proba vs indicatrice réelle."""
    y_onehot = np.zeros_like(proba)
    for i, cls in enumerate(classes):
        y_onehot[:, i] = (y_true.values == cls).astype(float)
    return float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))


def expected_calibration_error(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict]]:
    """
    ECE : découpe les prédictions en bins de confiance et compare, dans chaque bin,
    la confiance moyenne annoncée au taux de succès réel. Retourne aussi le détail
    par bin pour affichage (diagramme de fiabilité).
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bins_report = []
    n_total = len(confidences)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        n_in_bin = int(in_bin.sum())
        if n_in_bin == 0:
            continue
        avg_confidence = float(confidences[in_bin].mean())
        avg_accuracy = float(correct[in_bin].mean())
        ece += (n_in_bin / n_total) * abs(avg_confidence - avg_accuracy)
        bins_report.append(
            {
                "bin_range": f"{lo:.1f}-{hi:.1f}",
                "n_samples": n_in_bin,
                "avg_confidence": round(avg_confidence, 4),
                "avg_accuracy": round(avg_accuracy, 4),
            }
        )
    return ece, bins_report


def verify_calibration(
    proba: np.ndarray, y_true: pd.Series, classes: tuple[str, ...], ece_threshold: float = 0.05
) -> CalibrationReport:
    """
    Vérification statistique complète, à exécuter sur un jeu de données jamais utilisé
    ni pour l'entraînement du modèle ni pour la calibration elle-même (3e split indépendant).
    """
    pred_idx = np.argmax(proba, axis=1)
    confidences = proba[np.arange(len(proba)), pred_idx]
    predicted_classes = np.array([classes[i] for i in pred_idx])
    correct = (predicted_classes == y_true.values).astype(int)

    ece, bins_report = expected_calibration_error(confidences, correct)
    bs = brier_score(proba, y_true, classes)

    return CalibrationReport(
        brier_score=round(bs, 4),
        expected_calibration_error=round(ece, 4),
        n_samples=len(proba),
        reliability_bins=bins_report,
        is_well_calibrated=ece <= ece_threshold,
    )


def wilson_confidence_interval(n_successes: int, n_trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """
    Intervalle de confiance de Wilson pour une proportion — plus fiable que l'intervalle
    normal classique sur les petits échantillons ou les proportions extrêmes (ex. 95%).
    C'est CE calcul qui répond concrètement à la demande du point 27 : "Si le système
    annonce 80% sur 1000 situations, vérifier si environ 80% ont réellement abouti".
    """
    if n_trials == 0:
        return (0.0, 1.0)
    from scipy import stats as _stats

    z = _stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = n_successes / n_trials
    denominator = 1 + z**2 / n_trials
    center = (p_hat + z**2 / (2 * n_trials)) / denominator
    margin = (z * np.sqrt(p_hat * (1 - p_hat) / n_trials + z**2 / (4 * n_trials**2))) / denominator
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


@dataclass
class CalibrationCheckAtProbability:
    announced_probability: float   # ex 0.80
    n_situations: int
    observed_frequency: float
    confidence_interval_95: tuple[float, float]
    announced_within_interval: bool


def verify_probability_matches_frequency(
    proba: np.ndarray, y_true: pd.Series, classes: tuple[str, ...], target_probability: float, tolerance_band: float = 0.05
) -> CalibrationCheckAtProbability:
    """
    Implémentation directe de l'exemple du point 27 : parmi toutes les prédictions où
    le système a annoncé une probabilité proche de `target_probability` (± tolerance_band),
    quelle fraction s'est réellement réalisée ? Avec intervalle de confiance explicite,
    jamais une simple affirmation "c'est bien calibré".
    """
    pred_idx = np.argmax(proba, axis=1)
    confidences = proba[np.arange(len(proba)), pred_idx]
    predicted_classes = np.array([classes[i] for i in pred_idx])
    correct = (predicted_classes == y_true.values).astype(int)

    mask = np.abs(confidences - target_probability) <= tolerance_band
    n_situations = int(mask.sum())
    if n_situations == 0:
        return CalibrationCheckAtProbability(target_probability, 0, 0.0, (0.0, 1.0), False)

    n_correct = int(correct[mask].sum())
    observed_frequency = n_correct / n_situations
    ci = wilson_confidence_interval(n_correct, n_situations)
    within = bool(ci[0] <= target_probability <= ci[1])

    return CalibrationCheckAtProbability(
        announced_probability=target_probability,
        n_situations=n_situations,
        observed_frequency=round(observed_frequency, 4),
        confidence_interval_95=ci,
        announced_within_interval=within,
    )
