"""
FEATURE ENGINEERING — étape 7.

Règle absolue anti-fuite de données : CHAQUE feature ne doit utiliser que des
informations disponibles au moment `t` (rolling windows fermées à gauche, shift
positif uniquement). Le TARGET (rendement futur) est calculé séparément et
clairement marqué, jamais mélangé aux colonnes features utilisées à l'entraînement.

Toutes les fonctions opèrent sur un DataFrame OHLCV trié par timestamp croissant,
indexé par timestamp, colonnes : open, high, low, close, volume.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureLeakageError(Exception):
    """Levée si une opération risquerait d'introduire une fuite de données futures."""


def _require_sorted(df: pd.DataFrame) -> None:
    if not df.index.is_monotonic_increasing:
        raise FeatureLeakageError(
            "Le DataFrame doit être trié par timestamp croissant avant le feature engineering."
        )


# ---------------------------------------------------------------------------
# Familles de features (point 7)
# ---------------------------------------------------------------------------

def add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    """Retours / prix relatifs — uniquement basés sur close[t] vs close[t-k]."""
    out = df.copy()
    for k in (1, 3, 5, 10, 20):
        out[f"return_{k}"] = out["close"].pct_change(k)
    out["log_return_1"] = np.log(out["close"] / out["close"].shift(1))
    # position du close dans le range de la bougie courante (0=low,1=high) — dispo à t
    rng = (out["high"] - out["low"]).replace(0, np.nan)
    out["close_position_in_range"] = (out["close"] - out["low"]) / rng
    return out


def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """Momentum : ROC + RSI classique (calculé sur fenêtres passées uniquement)."""
    out = df.copy()
    for k in (5, 10, 20):
        out[f"roc_{k}"] = out["close"].pct_change(k) * 100

    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14, min_periods=14).mean()
    avg_loss = loss.rolling(14, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))
    return out


def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """Volatilité : écart-type des retours + ATR (Average True Range)."""
    out = df.copy()
    log_ret = np.log(out["close"] / out["close"].shift(1))
    for k in (10, 20, 50):
        out[f"volatility_{k}"] = log_ret.rolling(k, min_periods=k).std()

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(14, min_periods=14).mean()
    out["atr_pct_14"] = out["atr_14"] / out["close"]
    return out


def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tendance : moyennes mobiles, écart au prix, pente."""
    out = df.copy()
    for k in (10, 20, 50, 200):
        ma = out["close"].rolling(k, min_periods=k).mean()
        out[f"ma_{k}"] = ma
        out[f"dist_to_ma_{k}"] = (out["close"] - ma) / ma

    out["ma_slope_20"] = out["close"].rolling(20, min_periods=20).mean().diff(5)
    # croisement de moyennes (proxy simple de tendance directionnelle)
    out["ma_cross_10_50"] = out.get("ma_10", out["close"].rolling(10).mean()) - out.get(
        "ma_50", out["close"].rolling(50).mean()
    )
    return out


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features de volume."""
    out = df.copy()
    vol_ma_20 = out["volume"].rolling(20, min_periods=20).mean()
    out["volume_ma_20"] = vol_ma_20
    out["relative_volume_20"] = out["volume"] / vol_ma_20.replace(0, np.nan)
    out["volume_change_1"] = out["volume"].pct_change(1)
    # Volume x direction de la bougie (proxy pression acheteuse/vendeuse)
    direction = np.sign(out["close"] - out["open"])
    out["signed_volume"] = out["volume"] * direction
    return out


def add_correlation_features(
    df: pd.DataFrame, reference_series: dict[str, pd.Series], window: int = 50
) -> pd.DataFrame:
    """
    Corrélation glissante avec d'autres séries (ex. un autre actif ou timeframe),
    UNIQUEMENT si ces données sont réellement disponibles — sinon la colonne
    n'est simplement pas créée (jamais de valeur inventée).
    """
    out = df.copy()
    own_returns = out["close"].pct_change()
    for name, series in reference_series.items():
        aligned = series.reindex(out.index).ffill(limit=3)
        if aligned.isna().all():
            continue  # donnée indisponible pour cette période : on ne fabrique rien
        ref_returns = aligned.pct_change()
        out[f"corr_{name}_{window}"] = own_returns.rolling(window, min_periods=window).corr(ref_returns)
    return out


# ---------------------------------------------------------------------------
# Gestion des valeurs manquantes (point 7) — jamais de comblement qui utiliserait le futur
# ---------------------------------------------------------------------------

def handle_missing_values(df: pd.DataFrame, max_ffill: int = 2) -> pd.DataFrame:
    """
    Politique explicite :
      - forward-fill limité (max_ffill bougies) pour les micro-trous de flux temps réel ;
      - jamais de bfill (ce serait une fuite du futur vers le passé) ;
      - les lignes encore incomplètes après ffill limité sont supprimées, pas imputées
        arbitrairement (une valeur inventée dégraderait silencieusement la fiabilité).
    """
    out = df.ffill(limit=max_ffill)
    n_before = len(out)
    out = out.dropna()
    n_dropped = n_before - len(out)
    if n_dropped:
        out.attrs["rows_dropped_for_missing_values"] = n_dropped
    return out


# ---------------------------------------------------------------------------
# Cible (target) — construite et isolée séparément des features
# ---------------------------------------------------------------------------

def build_target(df: pd.DataFrame, horizon: int, threshold: float = 0.0015) -> pd.Series:
    """
    Target à horizon `horizon` bougies dans le futur, basé sur close[t+horizon].
    threshold : bande morte en % pour distinguer hausse/neutre/baisse (évite de
    classer du bruit comme un mouvement directionnel).

    IMPORTANT : cette série contient volontairement des NaN sur les dernières
    `horizon` lignes (le futur n'existe pas encore) — à droper avant l'entraînement,
    jamais à imputer.
    """
    future_return = df["close"].shift(-horizon) / df["close"] - 1
    target = pd.Series(index=df.index, dtype="object")
    target[future_return > threshold] = "hausse"
    target[future_return < -threshold] = "baisse"
    target[(future_return >= -threshold) & (future_return <= threshold)] = "neutre"
    target[future_return.isna()] = np.nan
    return target


class MultiTimeframeFeatureEngineer:
    """Point d'entrée unique : construit le jeu de features complet pour un timeframe,
    avec option d'ajouter des features cross-timeframe déjà agrégées en amont
    (ex. tendance du 1h injectée dans le feature set du 15m)."""

    FEATURE_BUILDERS = (
        add_return_features,
        add_momentum_features,
        add_volatility_features,
        add_trend_features,
        add_volume_features,
    )

    def build(
        self,
        df: pd.DataFrame,
        higher_timeframe_context: dict[str, pd.Series] | None = None,
        drop_missing: bool = True,
    ) -> pd.DataFrame:
        _require_sorted(df)
        out = df.copy()
        for builder in self.FEATURE_BUILDERS:
            out = builder(out)

        if higher_timeframe_context:
            out = add_correlation_features(out, higher_timeframe_context)
            for name, series in higher_timeframe_context.items():
                # ré-échantillonnage vers le bas uniquement (jamais l'inverse -> pas de leakage)
                aligned = series.reindex(out.index).ffill(limit=5)
                out[f"htf_{name}"] = aligned

        if drop_missing:
            out = handle_missing_values(out)
        return out
