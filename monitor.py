"""
MONITORING — point 21.

Agrège en continu les métriques du système à partir du flux de décisions/résultats
(typiquement lu depuis PredictionLog en base). Conçu comme une fenêtre glissante :
`record()` ajoute un événement, `snapshot()` retourne l'état courant sans recalcul
coûteux sur tout l'historique (fenêtre bornée par `window_size`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class PredictionEvent:
    timestamp: datetime
    decision: str                # "SIGNAL_VALIDE" | "PAS_DE_SIGNAL"
    predicted_class: str | None
    confidence: float | None
    outcome_correct: bool | None  # None tant que le résultat réel n'est pas connu
    data_quality_score: float
    regime: str
    latency_ms: float
    error: str | None = None      # message d'erreur système si l'évaluation a échoué


@dataclass
class MonitoringSnapshot:
    n_events: int
    signal_rate: float             # fraction de PAS_DE_SIGNAL évitée (= taux de signaux émis)
    rejection_rate: float          # fraction PAS_DE_SIGNAL
    rolling_accuracy: float | None
    rolling_calibration_gap: float | None  # |confiance moyenne - exactitude moyenne| sur les signaux résolus
    error_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_data_quality: float
    regime_distribution: dict = field(default_factory=dict)
    alerts: list[str] = field(default_factory=list)


class SystemMonitor:
    def __init__(
        self,
        window_size: int = 500,
        max_error_rate: float = 0.02,
        max_latency_ms: float = 2000.0,
        min_data_quality: float = 0.85,
        max_calibration_gap: float = 0.15,
    ):
        self.window: deque[PredictionEvent] = deque(maxlen=window_size)
        self.max_error_rate = max_error_rate
        self.max_latency_ms = max_latency_ms
        self.min_data_quality = min_data_quality
        self.max_calibration_gap = max_calibration_gap

    def record(self, event: PredictionEvent) -> None:
        self.window.append(event)

    def snapshot(self) -> MonitoringSnapshot:
        if not self.window:
            return MonitoringSnapshot(0, 0.0, 0.0, None, None, 0.0, 0.0, 0.0, 0.0, {}, [])

        events = list(self.window)
        n = len(events)

        n_signals = sum(1 for e in events if e.decision == "SIGNAL_VALIDE")
        n_errors = sum(1 for e in events if e.error is not None)

        resolved = [e for e in events if e.outcome_correct is not None]
        rolling_accuracy = float(np.mean([e.outcome_correct for e in resolved])) if resolved else None

        calibrated_resolved = [e for e in resolved if e.confidence is not None]
        calibration_gap = None
        if calibrated_resolved:
            avg_conf = float(np.mean([e.confidence for e in calibrated_resolved]))
            avg_acc = float(np.mean([e.outcome_correct for e in calibrated_resolved]))
            calibration_gap = abs(avg_conf - avg_acc)

        latencies = np.array([e.latency_ms for e in events])
        regime_counts: dict[str, int] = {}
        for e in events:
            regime_counts[e.regime] = regime_counts.get(e.regime, 0) + 1
        regime_distribution = {k: round(v / n, 4) for k, v in regime_counts.items()}

        avg_quality = float(np.mean([e.data_quality_score for e in events]))
        error_rate = n_errors / n
        avg_latency = float(latencies.mean())
        p95_latency = float(np.percentile(latencies, 95))

        alerts: list[str] = []
        if error_rate > self.max_error_rate:
            alerts.append(f"Taux d'erreur système élevé : {error_rate:.1%} (seuil {self.max_error_rate:.1%}).")
        if p95_latency > self.max_latency_ms:
            alerts.append(f"Latence p95 dégradée : {p95_latency:.0f}ms (seuil {self.max_latency_ms:.0f}ms).")
        if avg_quality < self.min_data_quality:
            alerts.append(f"Qualité de données moyenne basse : {avg_quality:.1%} (seuil {self.min_data_quality:.1%}).")
        if calibration_gap is not None and calibration_gap > self.max_calibration_gap:
            alerts.append(f"Dérive de calibration détectée : écart de {calibration_gap:.1%}.")

        return MonitoringSnapshot(
            n_events=n,
            signal_rate=round(n_signals / n, 4),
            rejection_rate=round(1 - n_signals / n, 4),
            rolling_accuracy=round(rolling_accuracy, 4) if rolling_accuracy is not None else None,
            rolling_calibration_gap=round(calibration_gap, 4) if calibration_gap is not None else None,
            error_rate=round(error_rate, 4),
            avg_latency_ms=round(avg_latency, 2),
            p95_latency_ms=round(p95_latency, 2),
            avg_data_quality=round(avg_quality, 4),
            regime_distribution=regime_distribution,
            alerts=alerts,
        )
