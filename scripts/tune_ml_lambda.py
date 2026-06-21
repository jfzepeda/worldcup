"""Optuna tuning de ml_lambda (LightGBM Poisson).

Objetivo barato (~10s por trial): val poisson loss interno del fit (val_fraction=0.1).
Después de N trials, imprime los mejores params y opcionalmente corre un walk-forward
multi-modelo con ellos para confirmar la mejora.

Usage:
    uv run python scripts/tune_ml_lambda.py --trials 30 --asof 2024-01-01
    uv run python scripts/tune_ml_lambda.py --trials 30 --confirm-wf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import optuna
import pandas as pd

from worldcup_ml.features.builder import build_features
from worldcup_ml.ingest.results import load_results
from worldcup_ml.models.dixon_coles import _importance_weight  # noqa: F401
from worldcup_ml.models.ml_lambda import (
    ALL_FEATS,
    CATEGORICAL,
    _explode_perspectives,
    _ml_sample_weight,
)


def _build_train_val(features: pd.DataFrame, *, asof: pd.Timestamp,
                     val_fraction: float = 0.1):
    features = features.copy()
    features["match_date"] = pd.to_datetime(features["match_date"])
    df = features[features["match_date"] < asof].dropna(
        subset=["home_goals", "away_goals"]).copy()
    exploded = _explode_perspectives(df).dropna(subset=["goals"])
    exploded = exploded.sort_values("match_date").reset_index(drop=True)
    split = int(len(exploded) * (1.0 - val_fraction))
    return exploded.iloc[:split], exploded.iloc[split:]


def _objective(trial: optuna.Trial, train_df: pd.DataFrame, val_df: pd.DataFrame) -> float:
    params = dict(
        objective="poisson",
        metric="poisson",
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.10, log=True),
        num_leaves=trial.suggest_int("num_leaves", 16, 96),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 30, 250),
        feature_fraction=trial.suggest_float("feature_fraction", 0.6, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.6, 1.0),
        bagging_freq=1,
        lambda_l1=trial.suggest_float("lambda_l1", 0.0, 3.0),
        lambda_l2=trial.suggest_float("lambda_l2", 0.0, 3.0),
        verbose=-1,
    )
    half_life = trial.suggest_int("half_life_days", 120, 1095)

    asof = pd.to_datetime(train_df["match_date"]).max()
    w_train = _ml_sample_weight(
        train_df["match_date"], train_df["competition"],
        asof=asof, half_life_days=float(half_life), importance_weighting=True,
    )

    X_train = train_df[ALL_FEATS].copy()
    X_val = val_df[ALL_FEATS].copy()
    for cat in CATEGORICAL:
        X_train[cat] = X_train[cat].astype("category")
        X_val[cat] = X_val[cat].astype("category")
    y_train = train_df["goals"].astype(float).to_numpy()
    y_val = val_df["goals"].astype(float).to_numpy()

    train_set = lgb.Dataset(X_train, label=y_train, weight=w_train,
                            categorical_feature=CATEGORICAL, free_raw_data=False)
    val_set = lgb.Dataset(X_val, label=y_val, categorical_feature=CATEGORICAL,
                          reference=train_set, free_raw_data=False)

    booster = lgb.train(
        params,
        train_set,
        num_boost_round=1500,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)],
    )
    val_score = booster.best_score["val"]["poisson"]
    trial.set_user_attr("best_iter", booster.best_iteration)
    return float(val_score)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--asof", type=str, default="2024-01-01")
    ap.add_argument("--out", type=str, default="data/models/ml_lambda_best_params.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    asof = pd.Timestamp(args.asof)
    f = build_features(load_results())
    train_df, val_df = _build_train_val(f, asof=asof)
    print(f"train={len(train_df)} val={len(val_df)} asof={asof.date()}")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda t: _objective(t, train_df, val_df),
                   n_trials=args.trials, show_progress_bar=False)

    best = study.best_trial
    print(f"best trial: val poisson={best.value:.4f}")
    print("best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")
    print(f"  best_iter: {best.user_attrs.get('best_iter')}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "val_poisson": best.value,
        "params": best.params,
        "best_iter": best.user_attrs.get("best_iter"),
        "asof": str(asof.date()),
        "n_trials": args.trials,
    }, indent=2))
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
