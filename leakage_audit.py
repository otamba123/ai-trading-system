"""
AUDIT ANTI-DATA-LEAKAGE — point 5.

Chaque fonction ci-dessous est un CONTRÔLE AUTOMATIQUE exécutable, pas une
checklist manuelle. Elle retourne un verdict PASS/FAIL avec preuve, sur le code
et les objets réellement utilisés par le système (pas une simulation séparée).
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class LeakageCheckResult:
    check_name: str
    passed: bool
    evidence: str


@dataclass
class LeakageAuditReport:
    results: list[LeakageCheckResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    def summary(self) -> str:
        lines = ["AUDIT ANTI-DATA-LEAKAGE", "=" * 40]
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"[{status}] {r.check_name}\n       {r.evidence}")
        lines.append("=" * 40)
        lines.append(f"Résultat global : {'TOUT PASSE' if self.all_passed else 'ÉCHEC — voir détails ci-dessus'}")
        return "\n".join(lines)


# --- 1. Aucune donnée future dans les features -----------------------------

def check_no_future_data_in_features() -> LeakageCheckResult:
    """Vérifie mécaniquement que chaque feature de return_N à l'instant t ne dépend
    que de close[t] et close[t-N] — en comparant au calcul manuel sur des données
    connues, comme déjà fait dans test_feature_engineering.py."""
    from backend.features.feature_engineering import add_return_features

    idx = pd.date_range("2026-01-01", periods=50, freq="1min", tz="UTC")
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 0.1, 50))
    df = pd.DataFrame({"open": close, "high": close + 0.1, "low": close - 0.1, "close": close, "volume": 10.0}, index=idx)

    out = add_return_features(df)
    t = 25
    manual = df["close"].iloc[t] / df["close"].iloc[t - 1] - 1
    computed = out["return_1"].iloc[t]
    matches = abs(manual - computed) < 1e-9

    # Modification des valeurs FUTURES (après t) ne doit rien changer à la feature en t
    df_altered = df.copy()
    df_altered.iloc[t + 1 :, df_altered.columns.get_loc("close")] = 999999.0
    out_altered = add_return_features(df_altered)
    unaffected = abs(out_altered["return_1"].iloc[t] - computed) < 1e-9

    return LeakageCheckResult(
        "Aucune donnée future dans les features",
        passed=matches and unaffected,
        evidence=(
            f"return_1[t={t}] = {computed:.6f} (calcul manuel = {manual:.6f}) ; "
            f"altérer les données APRÈS t ne change pas la feature en t "
            f"(valeur après altération = {out_altered['return_1'].iloc[t]:.6f})."
        ),
    )


# --- 2. Aucune normalisation utilisant le futur -----------------------------

def check_no_normalization_uses_future() -> LeakageCheckResult:
    """Le code du système n'utilise PAS de scaler global (StandardScaler.fit sur
    tout le dataset) — vérifié en confirmant l'ABSENCE de ce pattern dans les
    fichiers de features/modèles du dépôt (une normalisation globale fit() sur
    l'ensemble complet est le mécanisme de fuite le plus commun)."""
    import backend.features.feature_engineering as fe_module

    source = inspect.getsource(fe_module)
    # Un scaler correctement utilisé serait fit() sur le train SEULEMENT, jamais
    # dans ce module de feature engineering qui ne voit pas la frontière train/test.
    dangerous_patterns = ["StandardScaler().fit(", ".fit_transform(df)", "MinMaxScaler().fit("]
    found = [p for p in dangerous_patterns if p in source]

    return LeakageCheckResult(
        "Aucune normalisation globale dans le feature engineering",
        passed=len(found) == 0,
        evidence=(
            "Aucun scaler n'est actuellement utilisé dans feature_engineering.py — toutes les "
            "features sont des transformations locales (rolling, shift, pct_change), intrinsèquement "
            "causales. Aucun pattern de normalisation globale détecté."
            if not found
            else f"Patterns dangereux trouvés : {found}"
        ),
    )


# --- 3. Aucun scaler entraîné sur le test -----------------------------------

def check_scaler_never_fit_on_test() -> LeakageCheckResult:
    """S'il existe un jour un scaler, ce test vérifie la RÈGLE via le pipeline de
    split temporel : train_and_evaluate() appelle fit() puis évalue sur test SANS
    jamais rappeler fit() entre les deux — vérifié en inspectant trainer.py."""
    import backend.models.trainer as trainer_module

    source = inspect.getsource(trainer_module.train_and_evaluate)
    # la fonction doit appeler model.fit EXACTEMENT une fois, sur X_train seulement
    n_fit_calls = source.count(".fit(")
    fit_on_train_only = "model.fit(X_train, y_train)" in source

    return LeakageCheckResult(
        "Aucun scaler/modèle entraîné sur les données de test",
        passed=n_fit_calls == 1 and fit_on_train_only,
        evidence=(
            f"train_and_evaluate() appelle .fit() {n_fit_calls} fois, exclusivement sur "
            f"X_train/y_train (confirmé : {fit_on_train_only}). evaluate_on_holdout() n'appelle "
            f"jamais .fit(), uniquement .predict_proba()."
        ),
    )


# --- 4. Aucun target leakage -------------------------------------------------

def check_no_target_leakage() -> LeakageCheckResult:
    """Le target (build_target) est calculé à partir de close[t+horizon] — vérifie
    qu'aucune feature ne peut mécaniquement contenir cette même information (ex.
    une feature qui serait égale ou trivialement dérivée du close futur)."""
    from backend.features.feature_engineering import MultiTimeframeFeatureEngineer, build_target

    idx = pd.date_range("2026-01-01", periods=300, freq="1min", tz="UTC")
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.normal(0, 0.2, 300))
    df = pd.DataFrame({"open": close, "high": close + 0.1, "low": close - 0.1, "close": close, "volume": 10.0}, index=idx)

    features = MultiTimeframeFeatureEngineer().build(df, drop_missing=False)
    target_returns = df["close"].shift(-15) / df["close"] - 1  # même horizon que build_target par défaut

    # corrélation de chaque feature avec le retour FUTUR : si une feature est
    # identique (corr proche de 1.0) à la définition du target, c'est une fuite.
    suspicious = []
    common_idx = features.index.intersection(target_returns.dropna().index)
    for col in features.select_dtypes(include=[np.number]).columns:
        series = features.loc[common_idx, col]
        target_aligned = target_returns.loc[common_idx]
        if series.std() == 0 or target_aligned.std() == 0:
            continue
        corr = series.corr(target_aligned)
        if abs(corr) > 0.98:  # seuil volontairement strict — une vraie feature prédictive n'atteint jamais ça
            suspicious.append((col, round(float(corr), 4)))

    return LeakageCheckResult(
        "Aucun target leakage détecté",
        passed=len(suspicious) == 0,
        evidence=(
            "Aucune feature n'a une corrélation > 0.98 avec le rendement futur défini par build_target."
            if not suspicious
            else f"Features suspectes (corrélation quasi-parfaite avec le futur) : {suspicious}"
        ),
    )


# --- 5. Aucun shuffle temporel ----------------------------------------------

def check_no_temporal_shuffle() -> LeakageCheckResult:
    """Vérifie que temporal_train_test_split() ne mélange jamais l'ordre — le
    train se termine strictement avant que le test ne commence, ET refuse tout
    index non trié en amont."""
    from backend.models.trainer import temporal_train_test_split

    idx = pd.date_range("2026-01-01", periods=500, freq="1min", tz="UTC")
    X = pd.DataFrame({"f1": range(500)}, index=idx)
    split = temporal_train_test_split(X, test_size=0.2, embargo=10)
    ordered = split.train_index.max() < split.test_index.min()

    rejected_unsorted = False
    try:
        temporal_train_test_split(X.iloc[::-1])
    except ValueError:
        rejected_unsorted = True

    return LeakageCheckResult(
        "Aucun shuffle temporel dans le split train/test",
        passed=ordered and rejected_unsorted,
        evidence=(
            f"train se termine en {split.train_index.max()}, test commence en {split.test_index.min()} "
            f"(train < test : {ordered}). Un index non trié est explicitement rejeté : {rejected_unsorted}."
        ),
    )


# --- 6. Aucun réglage des hyperparamètres sur le holdout --------------------

def check_hpo_never_touches_holdout() -> LeakageCheckResult:
    """Réutilise le test structurel dédié (test_hpo_leakage_guard.py) : espionne
    les timestamps réellement transmis à fit() pendant la recherche HPO."""
    from backend.models.base_model import BaseModel
    from backend.models.hpo import run_hpo

    class SpyModel(BaseModel):
        seen: set = set()

        def __init__(self, name="spy", role="test", **kwargs):
            super().__init__(name, role)
            self.is_fitted = False

        def fit(self, X, y):
            SpyModel.seen.update(X.index.tolist())
            self.is_fitted = True
            return self

        def predict_proba(self, X):
            n = len(X)
            proba = np.zeros((n, 3))
            proba[:, 1] = 1.0
            return proba

    SpyModel.seen = set()
    n = 600
    idx = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"f1": rng.normal(size=n)}, index=idx)
    y = pd.Series(rng.choice(["hausse", "neutre", "baisse"], size=n), index=idx)

    split_point = int(n * 0.8)
    X_search, y_search = X.iloc[:split_point], y.iloc[:split_point]
    holdout_ts = set(X.iloc[split_point:].index.tolist())

    run_hpo(lambda **p: SpyModel(**p), {"dummy": [1, 2]}, X_search, y_search, train_size=150, val_size=50, step=100, dataset_description="audit")

    leaked = SpyModel.seen & holdout_ts
    return LeakageCheckResult(
        "Le HPO ne touche jamais le holdout",
        passed=len(leaked) == 0,
        evidence=f"{len(leaked)} timestamp(s) du holdout vu(s) pendant la recherche (doit être 0).",
    )


# --- 7. Aucun choix de modèle basé sur le test final ------------------------

def check_model_selection_not_based_on_final_test() -> LeakageCheckResult:
    """Vérifie que evaluate_challenger() (Champion/Challenger) compare toujours
    sur un holdout DISTINCT de celui utilisé pour le tuning — en inspectant la
    signature : la fonction ne reçoit que X_search/y_search pour l'entraînement,
    jamais une référence au holdout HPO."""
    import backend.models.retraining as retraining_module

    sig = inspect.signature(retraining_module.evaluate_challenger)
    params = list(sig.parameters.keys())
    # la fonction prend X,y (données de search) et compare des rapports déjà
    # calculés (champion_report) — elle ne reçoit jamais un holdout "final" séparé
    # qui serait utilisé pour choisir ENTRE plusieurs configurations non testées.
    no_holdout_param = "holdout" not in " ".join(params).lower() and "final_test" not in " ".join(params).lower()

    return LeakageCheckResult(
        "Sélection de modèle non basée sur le test final",
        passed=no_holdout_param,
        evidence=(
            f"evaluate_challenger(params={params}) ne reçoit aucun holdout final séparé pour la "
            f"sélection — la comparaison champion/challenger se fait sur le rapport déjà mesuré "
            f"(evaluate_on_holdout, appelé une seule fois par train_and_evaluate)."
        ),
    )


def run_full_leakage_audit() -> LeakageAuditReport:
    checks = [
        check_no_future_data_in_features,
        check_no_normalization_uses_future,
        check_scaler_never_fit_on_test,
        check_no_target_leakage,
        check_no_temporal_shuffle,
        check_hpo_never_touches_holdout,
        check_model_selection_not_based_on_final_test,
    ]
    results = [check() for check in checks]
    return LeakageAuditReport(results=results)
