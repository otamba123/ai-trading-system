"""
VALIDATION DE LA CIBLE DE QUALITÉ 95% — point 7.

Ce module ne "vise" rien : il MESURE et AFFICHE, point final. La cible de 95%
n'apparaît nulle part comme paramètre par défaut ni comme seuil de coupure —
un résultat de 60% s'affiche 60%, un résultat de 95% doit être démontré sur
holdout avec intervalle de confiance, jamais affirmé sans preuve.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.models.calibration import verify_probability_matches_frequency, wilson_confidence_interval
from backend.models.trainer import EvaluationReport


@dataclass
class QualityTargetReport:
    measured_accuracy: float
    confidence_interval_95: tuple[float, float]
    n_holdout_samples: int
    meets_95_target: bool
    meets_95_target_with_confidence: bool  # vrai seulement si l'intervalle ENTIER est >= 0.95
    calibration_verified: bool
    calibration_gap_at_announced_confidence: float | None
    honest_statement: str


def validate_quality_target(
    holdout_report: EvaluationReport,
    proba: "np.ndarray",
    y_true: "pd.Series",
    classes: tuple[str, ...],
    target: float = 0.95,
) -> QualityTargetReport:
    """
    Ne renvoie JAMAIS `target` tel quel — toujours la mesure réelle. La condition
    `meets_95_target_with_confidence` exige que la BORNE BASSE de l'intervalle de
    confiance à 95% dépasse la cible, pas seulement l'estimation ponctuelle — un
    résultat de 95.1% sur 30 échantillons ne compte pas comme "démontré".
    """
    n = holdout_report.n_test
    n_correct = round(holdout_report.accuracy * n)
    ci_low, ci_high = wilson_confidence_interval(n_correct, n)

    meets_point_estimate = bool(holdout_report.accuracy >= target)
    meets_with_confidence = bool(ci_low >= target)

    # Vérifie la calibration à la confiance moyenne réellement observée (pas à 95%
    # arbitrairement — à ce que le système annonce vraiment)
    calibration_check = None
    calibration_verified = False
    if len(proba) > 0:
        top_confidences = proba.max(axis=1)
        avg_confidence = float(top_confidences.mean())
        calibration_check = verify_probability_matches_frequency(proba, y_true, classes, target_probability=avg_confidence, tolerance_band=0.05)
        calibration_verified = bool(calibration_check.announced_within_interval)

    if meets_with_confidence:
        statement = (
            f"La cible de {target:.0%} est DÉMONTRÉE : accuracy mesurée {holdout_report.accuracy:.2%} "
            f"sur {n} échantillons holdout, intervalle de confiance à 95% = [{ci_low:.2%}, {ci_high:.2%}] "
            f"(borne basse >= cible)."
        )
    elif meets_point_estimate:
        statement = (
            f"Accuracy ponctuelle {holdout_report.accuracy:.2%} atteint la cible de {target:.0%}, MAIS "
            f"l'intervalle de confiance [{ci_low:.2%}, {ci_high:.2%}] ne le garantit pas statistiquement "
            f"— échantillon probablement trop petit ou résultat à la limite. Ne pas afficher comme acquis."
        )
    else:
        statement = (
            f"Accuracy mesurée : {holdout_report.accuracy:.2%} (IC95% [{ci_low:.2%}, {ci_high:.2%}]) sur "
            f"{n} échantillons — sous la cible de {target:.0%}. C'est le résultat honnête, affiché tel quel."
        )

    return QualityTargetReport(
        measured_accuracy=round(holdout_report.accuracy, 4),
        confidence_interval_95=(ci_low, ci_high),
        n_holdout_samples=n,
        meets_95_target=meets_point_estimate,
        meets_95_target_with_confidence=meets_with_confidence,
        calibration_verified=calibration_verified,
        calibration_gap_at_announced_confidence=(
            round(abs(calibration_check.observed_frequency - calibration_check.announced_probability), 4)
            if calibration_check and calibration_check.n_situations > 0
            else None
        ),
        honest_statement=statement,
    )
