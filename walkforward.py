"""
WALK-FORWARD VALIDATION — point 18.

Fenêtres glissantes : entraînement -> validation -> test hors échantillon,
déplacées automatiquement dans le temps. Chaque fenêtre de test ne voit QUE des
données postérieures à son propre entraînement — jamais de retour en arrière.
Agrège les résultats sur toutes les fenêtres et compare à un benchmark simple.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class WalkForwardWindow:
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


@dataclass
class WindowResult:
    window: WalkForwardWindow
    test_metric: float
    benchmark_metric: float
    n_test_samples: int


@dataclass
class WalkForwardReport:
    window_results: list[WindowResult] = field(default_factory=list)
    mean_test_metric: float = 0.0
    std_test_metric: float = 0.0
    mean_benchmark_metric: float = 0.0
    beats_benchmark_fraction: float = 0.0  # fraction des fenêtres où le système bat le benchmark
    is_consistent: bool = False  # vrai si le système bat le benchmark sur une majorité de fenêtres


def generate_windows(
    n_samples: int, train_size: int, val_size: int, test_size: int, step: int
) -> list[WalkForwardWindow]:
    """Génère les fenêtres glissantes. Aucun chevauchement train/test possible par construction :
    chaque segment démarre strictement après la fin du segment précédent."""
    windows = []
    start = 0
    while True:
        train_start = start
        train_end = train_start + train_size
        val_start = train_end
        val_end = val_start + val_size
        test_start = val_end
        test_end = test_start + test_size
        if test_end > n_samples:
            break
        windows.append(WalkForwardWindow(train_start, train_end, val_start, val_end, test_start, test_end))
        start += step
    return windows


def run_walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    train_fn: Callable[[pd.DataFrame, pd.Series], object],
    predict_fn: Callable[[object, pd.DataFrame], np.ndarray],
    metric_fn: Callable[[np.ndarray, pd.Series], float],
    benchmark_fn: Callable[[pd.DataFrame, pd.Series], float],
    train_size: int,
    val_size: int,
    test_size: int,
    step: int,
) -> WalkForwardReport:
    """
    train_fn(X_train, y_train) -> model
    predict_fn(model, X_test) -> predictions
    metric_fn(predictions, y_test) -> float (plus haut = meilleur)
    benchmark_fn(X_test, y_test) -> float, sur la MÊME fenêtre de test (comparaison équitable)
    """
    if not X.index.is_monotonic_increasing:
        raise ValueError("X doit être trié chronologiquement.")

    windows = generate_windows(len(X), train_size, val_size, test_size, step)
    if not windows:
        raise ValueError("Aucune fenêtre générée — vérifie que train+val+test <= len(X).")

    results: list[WindowResult] = []
    for w in windows:
        X_train, y_train = X.iloc[w.train_start : w.train_end], y.iloc[w.train_start : w.train_end]
        X_test, y_test = X.iloc[w.test_start : w.test_end], y.iloc[w.test_start : w.test_end]

        model = train_fn(X_train, y_train)
        preds = predict_fn(model, X_test)
        test_metric = metric_fn(preds, y_test)
        benchmark_metric = benchmark_fn(X_test, y_test)

        results.append(WindowResult(w, test_metric, benchmark_metric, len(X_test)))

    test_metrics = np.array([r.test_metric for r in results])
    benchmark_metrics = np.array([r.benchmark_metric for r in results])
    beats = float((test_metrics > benchmark_metrics).mean())

    return WalkForwardReport(
        window_results=results,
        mean_test_metric=round(float(test_metrics.mean()), 4),
        std_test_metric=round(float(test_metrics.std()), 4),
        mean_benchmark_metric=round(float(benchmark_metrics.mean()), 4),
        beats_benchmark_fraction=round(beats, 4),
        is_consistent=beats > 0.5,
    )
