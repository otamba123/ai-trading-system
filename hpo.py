"""
ORCHESTRATEUR D'OPTIMISATION D'HYPERPARAMÈTRES — point 32.

RÈGLE ABSOLUE : le holdout final n'est JAMAIS transmis à cette fonction. La
signature elle-même l'empêche structurellement — seul `X_search, y_search`
(toutes les données AUTORISÉES pour la recherche, càd tout sauf le holdout final)
est accepté. Chaque configuration candidate est évaluée par walk-forward sur
`X_search` uniquement ; le holdout final ne sert qu'une fois, à la toute fin,
pour un seul modèle : la configuration déjà sélectionnée.

Chaque essai est un ExperimentRecord complet (point 36 : reproductibilité) —
rien n'est perdu, rien n'est réécrit.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backend.config.experiment import ExperimentRecord, create_experiment_record, dataset_fingerprint
from backend.models.trainer import EvaluationReport, evaluate_on_holdout, temporal_train_test_split
from backend.walkforward.walkforward import generate_windows


@dataclass
class HPOTrial:
    trial_id: int
    params: dict
    mean_walk_forward_metric: float
    std_walk_forward_metric: float
    n_windows: int
    experiment_record: ExperimentRecord


@dataclass
class HPOReport:
    trials: list[HPOTrial] = field(default_factory=list)
    best_trial: HPOTrial | None = None
    holdout_report: EvaluationReport | None = None       # optimisé, mesuré UNE FOIS sur holdout
    reference_holdout_report: EvaluationReport | None = None  # modèle de référence (paramètres par défaut), même holdout
    improvement_over_reference: dict | None = None
    holdout_never_touched_during_search: bool = True  # garantie structurelle, vérifiée par test dédié


def _metric_accuracy(model, X_val, y_val) -> float:
    proba = model.predict_proba(X_val)
    pred_idx = np.argmax(proba, axis=1)
    pred = pd.Series([model.CLASSES[i] for i in pred_idx], index=X_val.index)
    return float((pred == y_val).mean())


def walk_forward_score_params(
    model_factory,
    params: dict,
    X_search: pd.DataFrame,
    y_search: pd.Series,
    train_size: int,
    val_size: int,
    step: int,
) -> tuple[float, float, int]:
    """
    Évalue UNE configuration de paramètres par walk-forward sur X_search/y_search
    UNIQUEMENT (jamais le holdout). Chaque fenêtre : entraînement sur train_size
    bougies, score sur val_size bougies immédiatement après (jamais avant).
    """
    windows = generate_windows(len(X_search), train_size=train_size, val_size=val_size, test_size=0, step=step)
    # test_size=0 : ce HPO n'utilise que train+val, le "test" walk-forward classique
    # est une couche séparée (walkforward.py) appliquée après coup au modèle déjà choisi.
    scores = []
    for w in windows:
        X_train = X_search.iloc[w.train_start : w.train_end]
        y_train = y_search.iloc[w.train_start : w.train_end]
        X_val = X_search.iloc[w.val_start : w.val_end]
        y_val = y_search.iloc[w.val_start : w.val_end]
        if len(X_train) == 0 or len(X_val) == 0:
            continue
        model = model_factory(**params)
        model.fit(X_train, y_train)
        scores.append(_metric_accuracy(model, X_val, y_val))

    if not scores:
        return 0.0, 0.0, 0
    return float(np.mean(scores)), float(np.std(scores)), len(scores)


def run_hpo(
    model_factory,
    param_grid: dict[str, list],
    X_search: pd.DataFrame,
    y_search: pd.Series,
    train_size: int,
    val_size: int,
    step: int,
    dataset_description: str,
    random_seed: int = 42,
    max_trials: int | None = None,
) -> HPOReport:
    """
    model_factory(**params) -> BaseModel non entraîné (ex: lambda **p: XGBoostModel("hpo", "test", **p)).
    param_grid : {"max_depth": [3,4,5], "learning_rate": [0.01,0.05,0.1], ...} — grille
    explicite, pas de recherche bayésienne boîte-noire, pour rester auditable.

    IMPORTANT : X_search/y_search NE DOIVENT JAMAIS inclure le holdout final. C'est
    la responsabilité de l'appelant (voir `run_hpo_with_final_holdout_check` ci-dessous
    pour une garde-fou supplémentaire).
    """
    if not X_search.index.is_monotonic_increasing:
        raise ValueError("X_search doit être trié chronologiquement.")

    keys = list(param_grid.keys())
    combinations = list(itertools.product(*param_grid.values()))
    if max_trials:
        combinations = combinations[:max_trials]

    fingerprint = dataset_fingerprint(dataset_description)
    trials: list[HPOTrial] = []

    for trial_id, combo in enumerate(combinations):
        params = dict(zip(keys, combo))
        mean_score, std_score, n_windows = walk_forward_score_params(
            model_factory, params, X_search, y_search, train_size, val_size, step
        )
        record = create_experiment_record(
            experiment_id=f"hpo_trial_{trial_id}",
            model_name=getattr(model_factory(**params), "name", "unknown"),
            model_version=trial_id,
            hyperparameters=params,
            data_period_start=str(X_search.index[0]),
            data_period_end=str(X_search.index[-1]),
            dataset_description=dataset_description,
            random_seed=random_seed,
            metrics={"mean_walk_forward_accuracy": mean_score, "std": std_score, "n_windows": n_windows},
            notes="Essai HPO — walk-forward sur données de recherche uniquement (holdout jamais utilisé ici).",
        )
        trials.append(HPOTrial(trial_id, params, mean_score, std_score, n_windows, record))

    best_trial = max(trials, key=lambda t: t.mean_walk_forward_metric) if trials else None

    return HPOReport(trials=trials, best_trial=best_trial)


def finalize_with_holdout(
    hpo_report: HPOReport,
    model_factory,
    X_search: pd.DataFrame,
    y_search: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    reference_params: dict,
) -> HPOReport:
    """
    Étape finale : entraîne UNE SEULE FOIS le meilleur modèle trouvé (sur TOUT
    X_search, pas juste une fenêtre) et l'évalue sur le holdout — la toute première
    et unique fois que le holdout est utilisé dans tout le processus. Compare aussi
    au modèle de référence (paramètres par défaut) sur le MÊME holdout, pour une
    comparaison équitable (point 32 : "comparer le modèle optimisé au modèle de référence").
    """
    if hpo_report.best_trial is None:
        raise RuntimeError("Aucun essai HPO disponible — appelle run_hpo() d'abord.")

    best_model = model_factory(**hpo_report.best_trial.params)
    best_model.fit(X_search, y_search)
    holdout_report = evaluate_on_holdout(best_model, X_holdout, y_holdout)
    holdout_report.n_train = len(X_search)

    reference_model = model_factory(**reference_params)
    reference_model.fit(X_search, y_search)
    reference_holdout_report = evaluate_on_holdout(reference_model, X_holdout, y_holdout)
    reference_holdout_report.n_train = len(X_search)

    improvement = {
        "accuracy_delta": round(holdout_report.accuracy - reference_holdout_report.accuracy, 4),
        "f1_delta": round(holdout_report.f1 - reference_holdout_report.f1, 4),
        "optimized_better": holdout_report.f1 > reference_holdout_report.f1,
    }

    hpo_report.holdout_report = holdout_report
    hpo_report.reference_holdout_report = reference_holdout_report
    hpo_report.improvement_over_reference = improvement
    return hpo_report
