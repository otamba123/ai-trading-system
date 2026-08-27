"""
AUDIT COMPLET — point 37.

Assemble la chaîne complète Données -> Features -> Modèles -> Probabilités ->
Critic -> Meta-Model -> Risk Engine -> Signal -> Résultat en UN SEUL enregistrement
traçable. Ne recalcule rien : capture les objets déjà produits par chaque étage,
pour garantir que ce qui est audité est exactement ce qui a été décidé.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class AuditRecord:
    audit_id: str
    timestamp: datetime

    # Données
    data_quality_score: float
    data_source: str
    symbol: str
    timeframe: str

    # Features (résumé, pas la matrice complète — trop volumineux pour un log)
    n_features_used: int
    feature_snapshot: dict  # dernières valeurs des features clés, pour rejouabilité manuelle

    # Modèles / Ensemble
    model_votes: list[dict]
    ensemble_proba: dict
    model_agreement_label: str

    # Régime
    market_regime: str
    regime_details: dict

    # Critic
    critic_verdict: str
    critic_reasons: list[str]

    # Meta-Model
    meta_decision: str
    meta_reasons: list[str]

    # Risk
    risk_approved: bool
    risk_reasons: list[str]

    # Résultat (rempli a posteriori)
    outcome_known: bool = False
    outcome_correct: bool | None = None
    outcome_pnl_pct: float | None = None

    def to_json(self) -> str:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return json.dumps(d, ensure_ascii=False, indent=2, default=str)


def build_audit_record(
    audit_id: str,
    data_quality_score: float,
    data_source: str,
    symbol: str,
    timeframe: str,
    feature_snapshot: dict,
    ensemble_result,   # EnsembleResult
    regime_report,     # RegimeReport
    critic_report,     # CriticReport
    trading_decision,  # TradingDecision
    risk_verdict=None, # RiskVerdict | None
) -> AuditRecord:
    """Point d'entrée unique : chaque module en amont passe son propre objet déjà
    produit, sans retraitement — l'audit reflète fidèlement ce qui a été décidé."""
    return AuditRecord(
        audit_id=audit_id,
        timestamp=datetime.now(timezone.utc),
        data_quality_score=data_quality_score,
        data_source=data_source,
        symbol=symbol,
        timeframe=timeframe,
        n_features_used=len(feature_snapshot),
        feature_snapshot=feature_snapshot,
        model_votes=[
            {"model": v.model_name, "role": v.role, "proba": v.proba, "predicted": v.predicted_class}
            for v in ensemble_result.votes
        ],
        ensemble_proba=ensemble_result.proba,
        model_agreement_label=ensemble_result.agreement_label,
        market_regime=regime_report.primary_regime,
        regime_details=regime_report.details,
        critic_verdict=critic_report.verdict.value if hasattr(critic_report.verdict, "value") else str(critic_report.verdict),
        critic_reasons=critic_report.reasons,
        meta_decision=trading_decision.decision,
        meta_reasons=trading_decision.reasons,
        risk_approved=risk_verdict.approved if risk_verdict else True,
        risk_reasons=risk_verdict.veto_reasons if risk_verdict else [],
    )
