"""Optuna tuning de Dixon-Coles.

Objetivo: minimizar log-loss multiclase en walk-forward 1-fold sobre held-out reciente.

Espacio de búsqueda:
- half_life_days ∈ [120, 1095]
- l2_attack_defense ∈ [1e-7, 1e-2] (log)
- min_team_matches ∈ [10, 40]
- importance_weighting ∈ {True, False}
- train_lookback_years ∈ [5, 15]

Usage:
    uv run python scripts/tune_dc.py --trials 25 --asof 2024-01-01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from worldcup_ml.eval.metrics import encode_result, log_loss_multiclass
from worldcup_ml.features.builder import build_features
from worldcup_ml.ingest.results import load_results
from worldcup_ml.models.dixon_coles import (
    FitConfig,
    fit,
    result_probs,
    score_matrix,
)


def _eval_split(features: pd.DataFrame, *, asof: pd.Timestamp, horizon_days: int = 365):
    f = features.copy()
    f["match_date"] = pd.to_datetime(f["match_date"])
    train = f[f["match_date"] < asof].dropna(subset=["home_goals", "away_goals"])
    end = asof + pd.Timedelta(days=horizon_days)
    test = f[(f["match_date"] >= asof) & (f["match_date"] < end)].dropna(
        subset=["home_goals", "away_goals"])
    return train, test


def _objective(trial: optuna.Trial, train: pd.DataFrame, test: pd.DataFrame,
               asof: pd.Timestamp) -> float:
    cfg = FitConfig(
        half_life_days=trial.suggest_int("half_life_days", 120, 1095),
        l2_attack_defense=trial.suggest_float("l2_attack_defense", 1e-7, 1e-2, log=True),
        min_team_matches=trial.suggest_int("min_team_matches", 10, 40),
        train_lookback_years=trial.suggest_int("train_lookback_years", 5, 15),
        importance_weighting=trial.suggest_categorical("importance_weighting", [True, False]),
        verbose=False,
    )
    try:
        params = fit(train, asof=asof, config=cfg)
    except (ValueError, RuntimeError) as e:
        # Fit puede fallar con configs muy restrictivas; reporta loss alta.
        print(f"trial fit failed: {e}")
        return 5.0

    lam, mu = params.lambda_mu(
        test["home_team"].tolist(),
        test["away_team"].tolist(),
        test["neutral_venue"].astype(bool).to_numpy(),
    )
    n = len(test)
    probs = np.zeros((n, 3))
    for i in range(n):
        mat = score_matrix(float(lam[i]), float(mu[i]), params.rho)
        r = result_probs(mat)
        probs[i, 0] = r["home_win"]
        probs[i, 1] = r["draw"]
        probs[i, 2] = r["away_win"]
    y = np.array([encode_result(int(h), int(a))
                  for h, a in zip(test["home_goals"], test["away_goals"], strict=True)])
    return float(log_loss_multiclass(probs, y).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--asof", type=str, default="2024-01-01")
    ap.add_argument("--horizon-days", type=int, default=365)
    ap.add_argument("--out", type=str, default="data/models/dc_best_params.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    asof = pd.Timestamp(args.asof)
    f = build_features(load_results())
    train, test = _eval_split(f, asof=asof, horizon_days=args.horizon_days)
    print(f"train={len(train)} test={len(test)} asof={asof.date()}")

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda t: _objective(t, train, test, asof),
                   n_trials=args.trials, show_progress_bar=False)

    best = study.best_trial
    print(f"best trial: log_loss={best.value:.4f}")
    print("best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "log_loss": best.value,
        "params": best.params,
        "asof": str(asof.date()),
        "horizon_days": args.horizon_days,
        "n_trials": args.trials,
    }, indent=2))
    print(f"saved → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
