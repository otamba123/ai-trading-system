"""
ANALYSE DES ERREURS — point 22 (partie 1).

Compare chaque prédiction résolue à son résultat réel et identifie les conditions
(régime, modèle) où le système se trompe le plus — nourrit ensuite les overrides
de poids de l'Ensemble (`set_regime_weight_override`) plutôt que de rester une
statistique inerte.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ResolvedPrediction:
    regime: str
    model_responsible: str
    predicted_class: str
    actual_class: str
    confidence: float


@dataclass
class ErrorAnalysisReport:
    overall_accuracy: float
    accuracy_by_regime: dict = field(default_factory=dict)
    accuracy_by_model: dict = field(default_factory=dict)
    worst_regime: str | None = None
    worst_model: str | None = None
    recommended_weight_overrides: list[tuple[str, str, float]] = field(default_factory=list)  # (regime, model, weight)


def analyze_errors(
    predictions: list[ResolvedPrediction], min_samples_for_recommendation: int = 20, degradation_threshold: float = 0.15
) -> ErrorAnalysisReport:
    """
    degradation_threshold : si l'accuracy d'un modèle dans un régime donné est
    inférieure de plus de `degradation_threshold` à son accuracy globale, on
    recommande de réduire son poids dans ce régime (jamais à zéro automatiquement,
    la décision finale reste supervisée).
    """
    if not predictions:
        return ErrorAnalysisReport(overall_accuracy=0.0)

    df = pd.DataFrame(
        [
            {
                "regime": p.regime,
                "model": p.model_responsible,
                "correct": p.predicted_class == p.actual_class,
            }
            for p in predictions
        ]
    )

    overall_accuracy = float(df["correct"].mean())

    acc_by_regime = df.groupby("regime")["correct"].mean().to_dict()
    acc_by_model = df.groupby("model")["correct"].mean().to_dict()

    worst_regime = min(acc_by_regime, key=acc_by_regime.get) if acc_by_regime else None
    worst_model = min(acc_by_model, key=acc_by_model.get) if acc_by_model else None

    recommendations: list[tuple[str, str, float]] = []
    global_model_acc = df.groupby("model")["correct"].mean().to_dict()
    grouped = df.groupby(["regime", "model"])
    for (regime, model), group in grouped:
        if len(group) < min_samples_for_recommendation:
            continue
        local_acc = group["correct"].mean()
        global_acc = global_model_acc.get(model, local_acc)
        if global_acc - local_acc >= degradation_threshold:
            # réduction proportionnelle à la dégradation, jamais un simple 0/1 arbitraire
            new_weight = max(0.1, 1.0 - (global_acc - local_acc))
            recommendations.append((regime, model, round(float(new_weight), 3)))

    return ErrorAnalysisReport(
        overall_accuracy=round(overall_accuracy, 4),
        accuracy_by_regime={k: round(float(v), 4) for k, v in acc_by_regime.items()},
        accuracy_by_model={k: round(float(v), 4) for k, v in acc_by_model.items()},
        worst_regime=worst_regime,
        worst_model=worst_model,
        recommended_weight_overrides=recommendations,
    )
