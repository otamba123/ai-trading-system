"""
KILL SWITCH — point 35.

Mécanisme de sécurité GLOBAL, en amont même du Risk Engine : si une condition
catastrophique est détectée, tout le système bascule en SYSTEM_HALT et ne peut
plus produire de signal, quelle que soit la confiance des modèles en aval.
La réactivation n'est jamais automatique — `reset()` doit être appelé explicitement
(typiquement par un humain après investigation), pour éviter qu'un système
défaillant ne se "répare" tout seul silencieusement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class KillSwitchState:
    halted: bool
    triggered_reasons: list[str] = field(default_factory=list)
    triggered_at: datetime | None = None


class KillSwitch:
    def __init__(
        self,
        max_drawdown_pct: float = 8.0,
        max_consecutive_system_errors: int = 5,
        max_data_invalid_rate: float = 0.3,
        max_concept_drift_severity: float = 0.5,
    ):
        self.max_drawdown_pct = max_drawdown_pct
        self.max_consecutive_system_errors = max_consecutive_system_errors
        self.max_data_invalid_rate = max_data_invalid_rate
        self.max_concept_drift_severity = max_concept_drift_severity
        self._state = KillSwitchState(halted=False)
        self._consecutive_errors = 0

    @property
    def is_halted(self) -> bool:
        return self._state.halted

    def record_system_error(self) -> None:
        self._consecutive_errors += 1
        if self._consecutive_errors >= self.max_consecutive_system_errors:
            self._trigger(f"{self._consecutive_errors} erreurs système consécutives.")

    def record_system_success(self) -> None:
        self._consecutive_errors = 0

    def check(
        self,
        current_drawdown_pct: float,
        data_invalid_rate: float,
        concept_drift_severity: float,
        model_health_ok: bool,
    ) -> KillSwitchState:
        if self._state.halted:
            return self._state  # déjà à l'arrêt — reste à l'arrêt jusqu'à reset() explicite

        reasons: list[str] = []
        if abs(current_drawdown_pct) >= self.max_drawdown_pct:
            reasons.append(f"Drawdown anormal : {current_drawdown_pct:.2f}% (seuil {self.max_drawdown_pct:.2f}%).")
        if data_invalid_rate >= self.max_data_invalid_rate:
            reasons.append(f"Taux de données invalides critique : {data_invalid_rate:.1%}.")
        if concept_drift_severity >= self.max_concept_drift_severity:
            reasons.append(f"Dérive de concept sévère détectée ({concept_drift_severity:.2f}).")
        if not model_health_ok:
            reasons.append("Défaillance modèle détectée (échec de chargement, prédiction invalide, etc.).")

        for r in reasons:
            self._trigger(r)

        return self._state

    def _trigger(self, reason: str) -> None:
        self._state.halted = True
        if reason not in self._state.triggered_reasons:
            self._state.triggered_reasons.append(reason)
        if self._state.triggered_at is None:
            self._state.triggered_at = datetime.now(timezone.utc)

    def reset(self, confirmed_by: str) -> None:
        """Réactivation MANUELLE uniquement. `confirmed_by` est obligatoire et
        conservé pour l'audit — jamais de reset anonyme ou automatique."""
        if not confirmed_by:
            raise ValueError("Un reset du kill switch doit être explicitement attribué (confirmed_by requis).")
        self._state = KillSwitchState(halted=False)
        self._consecutive_errors = 0
