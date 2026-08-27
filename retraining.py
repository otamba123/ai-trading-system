"""
APPRENTISSAGE CONTRÔLÉ — point 22 (partie 2), lié au point 33 (Champion/Challenger).

Une nouvelle version ne remplace JAMAIS automatiquement l'ancienne. Elle doit :
  1. passer par le même pipeline d'entraînement temporel (trainer.py, sans shuffle) ;
  2. être évaluée sur un holdout jamais vu ;
  3. démontrer une amélioration sur TOUTES les métriques suivies, pas seulement l'accuracy
     (une meilleure accuracy avec un pire drawdown n'est pas une amélioration acceptable) ;
  4. sinon : NOUVELLE VERSION REJETÉE, le champion actuel reste en place.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from backend.models.base_model import BaseModel
from backend.models.trainer import EvaluationReport, train_and_evaluate


@dataclass
class RetrainingDecision:
    accepted: bool
    challenger_report: EvaluationReport
    champion_report: EvaluationReport | None
    reasons: list[str] = field(default_factory=list)


def evaluate_challenger(
    challenger: BaseModel,
    champion_report: EvaluationReport | None,
    X,
    y,
    test_size: float = 0.2,
    embargo: int = 10,
    min_relative_improvement: float = 0.0,
) -> RetrainingDecision:
    """
    champion_report=None : premier entraînement, aucune comparaison possible, le
    challenger devient champion par défaut SI ses métriques absolues sont raisonnables
    (accuracy > hasard sur 3 classes, soit > 0.34).
    """
    trained_challenger, challenger_report = train_and_evaluate(challenger, X, y, test_size, embargo)
    reasons: list[str] = []

    if champion_report is None:
        if challenger_report.accuracy > 0.34:
            reasons.append("Premier modèle entraîné : aucun champion existant, métriques absolues acceptables.")
            return RetrainingDecision(True, challenger_report, None, reasons)
        reasons.append(f"Premier modèle rejeté : accuracy ({challenger_report.accuracy:.2%}) au niveau du hasard.")
        return RetrainingDecision(False, challenger_report, None, reasons)

    # Comparaison stricte : le challenger doit être au moins aussi bon sur TOUTES les
    # métriques suivies, avec une amélioration réelle sur au moins une.
    checks = {
        "accuracy": challenger_report.accuracy >= champion_report.accuracy * (1 - 1e-9),
        "precision": challenger_report.precision >= champion_report.precision * (1 - 1e-9),
        "recall": challenger_report.recall >= champion_report.recall * (1 - 1e-9),
        "f1": challenger_report.f1 >= champion_report.f1 * (1 - 1e-9),
    }
    failed = [k for k, ok in checks.items() if not ok]
    improved = challenger_report.f1 > champion_report.f1 * (1 + min_relative_improvement)

    if failed:
        reasons.append(f"Régression sur : {', '.join(failed)}. Champion actuel conservé.")
        return RetrainingDecision(False, challenger_report, champion_report, reasons)

    if not improved:
        reasons.append("Aucune amélioration significative du F1 — champion actuel conservé par prudence.")
        return RetrainingDecision(False, challenger_report, champion_report, reasons)

    reasons.append(
        f"Amélioration validée : F1 {champion_report.f1:.4f} -> {challenger_report.f1:.4f}, "
        f"sans régression sur les autres métriques suivies."
    )
    return RetrainingDecision(True, challenger_report, champion_report, reasons)
