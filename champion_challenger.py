"""
CHAMPION / CHALLENGER — point 33.

Formalise ce qu'implémente déjà `retraining.py` (`evaluate_challenger`) sous la
forme d'un état explicite : un Champion actif en production, un Challenger
optionnel en cours d'évaluation en parallèle (jamais en production tant qu'il n'a
pas démontré une amélioration robuste selon les règles de `evaluate_challenger`).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from backend.models.base_model import BaseModel
from backend.models.retraining import RetrainingDecision, evaluate_challenger
from backend.models.trainer import EvaluationReport


@dataclass
class ChampionRecord:
    model: BaseModel
    report: EvaluationReport
    promoted_at: datetime
    version: int


class ChampionChallengerManager:
    def __init__(self):
        self.champion: ChampionRecord | None = None
        self.challenger: BaseModel | None = None
        self._history: list[dict] = []
        self._version_counter = 0

    def submit_challenger(
        self, challenger: BaseModel, X, y, test_size: float = 0.2, embargo: int = 10
    ) -> RetrainingDecision:
        """Évalue le challenger dans les MÊMES conditions que le champion (même
        pipeline d'entraînement temporel). Ne promeut jamais automatiquement —
        retourne la décision, c'est à l'appelant (supervisé) de confirmer la promotion."""
        champion_report = self.champion.report if self.champion else None
        decision = evaluate_challenger(challenger, champion_report, X, y, test_size, embargo)

        self._history.append(
            {
                "timestamp": datetime.now(timezone.utc),
                "challenger_name": challenger.name,
                "accepted": decision.accepted,
                "reasons": decision.reasons,
                "challenger_metrics": {
                    "accuracy": decision.challenger_report.accuracy,
                    "f1": decision.challenger_report.f1,
                },
            }
        )
        self.challenger = challenger if decision.accepted else None
        return decision

    def promote_challenger(self, decision: RetrainingDecision) -> ChampionRecord:
        """Promotion EXPLICITE et distincte de l'évaluation — jamais automatique.
        Refuse la promotion si la décision associée n'était pas une acceptation."""
        if not decision.accepted:
            raise RuntimeError("Impossible de promouvoir un challenger dont la décision est un rejet.")
        self._version_counter += 1
        record = ChampionRecord(
            model=self.challenger,
            report=decision.challenger_report,
            promoted_at=datetime.now(timezone.utc),
            version=self._version_counter,
        )
        self.champion = record
        self.challenger = None
        return record

    def get_history(self) -> list[dict]:
        return list(self._history)
