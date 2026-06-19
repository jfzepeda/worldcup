"""Capa ML→λ (Alcance B): LightGBM con `objective="poisson"` que predice goles esperados.

Diseño
------
Un solo modelo simétrico, entrenado sobre filas en perspectiva "equipo / rival":
    fila = (team_features, opponent_features, contextual_features), target = goles del team
Se generan dos filas por partido (una desde cada lado) → duplica datos, simplifica simetría
y elimina la necesidad de mantener home/away como roles fijos en features.

El equipo "home" sigue siendo señalizable con una feature `is_home` (1/0) para que el modelo
pueda aprender la ventaja de campo. Si `neutral_venue=True`, se pone `is_home=0` en ambos
lados.

Para la inferencia: para un partido, se construyen 2 filas (perspectivas), se predicen 2
λ's, y se feedean en `score_matrix_dc` para obtener la matriz con corrección DC.

Sin tuning Optuna profundo — eso queda para post-torneo.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..logging_utils import get_logger

log = get_logger(__name__)


# Features que vamos a usar — debe ser un subset del feature store.
TEAM_FEATS = [
    "elo_self", "elo_opp", "elo_diff_signed",
    "gf_self_roll", "ga_self_roll",
    "gf_opp_roll", "ga_opp_roll",
    "ppg_self_roll", "ppg_opp_roll",
    "matches_self_seen", "matches_opp_seen",
    "rest_days_self", "rest_days_opp",
    "congestion_self", "congestion_opp",
    "h2h_self_winrate", "h2h_n",
    "is_home", "is_neutral",
    "is_host_self", "is_host_opp",
]
CATEGORICAL = ["competition", "stage"]
ALL_FEATS = TEAM_FEATS + CATEGORICAL


def _explode_perspectives(features: pd.DataFrame) -> pd.DataFrame:
    """Genera 2 filas por partido (home perspective + away perspective)."""
    df = features.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])

    home = pd.DataFrame({
        "match_id": df["match_id"],
        "match_date": df["match_date"],
        "team": df["home_team"],
        "opp": df["away_team"],
        "competition": df["competition"],
        "stage": df["stage"],
        "elo_self": df["elo_home"],
        "elo_opp": df["elo_away"],
        "elo_diff_signed": df["elo_diff"],
        "gf_self_roll": df["gf_home_roll"],
        "ga_self_roll": df["ga_home_roll"],
        "gf_opp_roll": df["gf_away_roll"],
        "ga_opp_roll": df["ga_away_roll"],
        "ppg_self_roll": df["ppg_home_roll"],
        "ppg_opp_roll": df["ppg_away_roll"],
        "matches_self_seen": df["matches_home_seen"],
        "matches_opp_seen": df["matches_away_seen"],
        "rest_days_self": df["rest_days_home"],
        "rest_days_opp": df["rest_days_away"],
        "congestion_self": df["congestion_home"],
        "congestion_opp": df["congestion_away"],
        "h2h_self_winrate": df["h2h_home_winrate"],
        "h2h_n": df["h2h_n"],
        "is_home": (~df["neutral_venue"]).astype(int),
        "is_neutral": df["neutral_venue"].astype(int),
        "is_host_self": df["is_host_home"].astype(int),
        "is_host_opp": df["is_host_away"].astype(int),
        "goals": df["home_goals"],
    })
    away = pd.DataFrame({
        "match_id": df["match_id"],
        "match_date": df["match_date"],
        "team": df["away_team"],
        "opp": df["home_team"],
        "competition": df["competition"],
        "stage": df["stage"],
        "elo_self": df["elo_away"],
        "elo_opp": df["elo_home"],
        "elo_diff_signed": -df["elo_diff"],
        "gf_self_roll": df["gf_away_roll"],
        "ga_self_roll": df["ga_away_roll"],
        "gf_opp_roll": df["gf_home_roll"],
        "ga_opp_roll": df["ga_home_roll"],
        "ppg_self_roll": df["ppg_away_roll"],
        "ppg_opp_roll": df["ppg_home_roll"],
        "matches_self_seen": df["matches_away_seen"],
        "matches_opp_seen": df["matches_home_seen"],
        "rest_days_self": df["rest_days_away"],
        "rest_days_opp": df["rest_days_home"],
        "congestion_self": df["congestion_away"],
        "congestion_opp": df["congestion_home"],
        "h2h_self_winrate": 1.0 - df["h2h_home_winrate"],
        "h2h_n": df["h2h_n"],
        "is_home": 0,   # nunca local
        "is_neutral": df["neutral_venue"].astype(int),
        "is_host_self": df["is_host_away"].astype(int),
        "is_host_opp": df["is_host_home"].astype(int),
        "goals": df["away_goals"],
    })
    return pd.concat([home, away], ignore_index=True)


@dataclass
class LambdaModel:
    booster: lgb.Booster
    feats: list[str]

    def predict_goals(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[self.feats], num_iteration=self.booster.best_iteration)


def fit_lambda_model(
    features: pd.DataFrame,
    *,
    val_fraction: float = 0.1,
    num_boost_round: int = 2000,
) -> LambdaModel:
    """Entrena LightGBM Poisson sobre las filas con goles conocidos."""
    df = features.dropna(subset=["home_goals", "away_goals"]).copy()
    exploded = _explode_perspectives(df).dropna(subset=["goals"])
    exploded = exploded.sort_values("match_date").reset_index(drop=True)

    # Split temporal (sin shuffle): últimas X% como validación.
    split = int(len(exploded) * (1.0 - val_fraction))
    train_df = exploded.iloc[:split]
    val_df = exploded.iloc[split:]

    X_train = train_df[ALL_FEATS].copy()
    y_train = train_df["goals"].astype(float).to_numpy()
    X_val = val_df[ALL_FEATS].copy()
    y_val = val_df["goals"].astype(float).to_numpy()

    for cat in CATEGORICAL:
        X_train[cat] = X_train[cat].astype("category")
        X_val[cat] = X_val[cat].astype("category")

    log.info("ml_lambda fit: train=%d val=%d", len(X_train), len(X_val))

    train_set = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICAL,
                            free_raw_data=False)
    val_set = lgb.Dataset(X_val, label=y_val, categorical_feature=CATEGORICAL,
                          reference=train_set, free_raw_data=False)

    params = dict(
        objective="poisson",
        metric="poisson",
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=80,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l1=0.5,
        lambda_l2=0.5,
        verbose=-1,
    )

    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    log.info("best_iter=%d best_score=%s",
             booster.best_iteration, booster.best_score)
    return LambdaModel(booster=booster, feats=ALL_FEATS)


def predict_match_lambdas(
    model: LambdaModel,
    features_row: pd.Series | dict,
) -> tuple[float, float]:
    """Devuelve (λ_home, μ_away) para un partido representado como una fila del feature store."""
    df = pd.DataFrame([features_row])
    df["match_date"] = pd.to_datetime(df["match_date"])
    df["home_goals"] = np.nan
    df["away_goals"] = np.nan
    exploded = _explode_perspectives(df)
    X = exploded[ALL_FEATS].copy()
    for cat in CATEGORICAL:
        X[cat] = X[cat].astype("category")
    preds = model.predict_goals(X)
    # primera fila = home perspective, segunda = away perspective
    return float(preds[0]), float(preds[1])
