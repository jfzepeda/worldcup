"""Fit y persiste calibración de temperatura sobre predicciones del último fold.

Usa el fold más reciente como calibration set (50/50 split). Persiste τ por modelo
a `data/models/calibration.json` para que serve lo consuma.

Usage:
    uv run python scripts/fit_calibration.py --asof 2024-01-01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from worldcup_ml.eval.calibration import fit_temperature
from worldcup_ml.eval.metrics import encode_result
from worldcup_ml.eval.walk_forward import _probs_from_lambdas
from worldcup_ml.features.builder import build_features
from worldcup_ml.ingest.results import load_results
from worldcup_ml.models.dixon_coles import FitConfig
from worldcup_ml.models.dixon_coles import fit as fit_dc
from worldcup_ml.models.ensemble import blend_lambda_vectors
from worldcup_ml.models.ml_lambda import fit_lambda_model, predict_lambdas_batch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", type=str, default="2024-01-01",
                    help="cutoff: train con datos anteriores; calibra con [asof, asof+1y)")
    ap.add_argument("--horizon-days", type=int, default=365)
    ap.add_argument("--alpha-dc", type=float, default=0.5)
    ap.add_argument("--out", type=str, default="data/models/calibration.json")
    args = ap.parse_args()

    asof = pd.Timestamp(args.asof)
    end = asof + pd.Timedelta(days=args.horizon_days)
    f = build_features(load_results())
    f["match_date"] = pd.to_datetime(f["match_date"])
    train = f[f["match_date"] < asof].dropna(subset=["home_goals", "away_goals"])
    cal = f[(f["match_date"] >= asof) & (f["match_date"] < end)].dropna(
        subset=["home_goals", "away_goals"])
    print(f"train={len(train)} cal={len(cal)}")

    dc_params = fit_dc(train, asof=asof, config=FitConfig(verbose=False))
    ml_model = fit_lambda_model(train)

    lam_dc, mu_dc = dc_params.lambda_mu(
        cal["home_team"].tolist(),
        cal["away_team"].tolist(),
        cal["neutral_venue"].astype(bool).to_numpy(),
    )
    lam_ml, mu_ml = predict_lambdas_batch(ml_model, cal)
    lam_en = blend_lambda_vectors(lam_dc, lam_ml, alpha=args.alpha_dc)
    mu_en = blend_lambda_vectors(mu_dc, mu_ml, alpha=args.alpha_dc)

    rho = dc_params.rho
    probs_dc = _probs_from_lambdas(lam_dc, mu_dc, rho)
    probs_ml = _probs_from_lambdas(lam_ml, mu_ml, rho)
    probs_en = _probs_from_lambdas(lam_en, mu_en, rho)

    y = np.array([encode_result(int(h), int(a))
                  for h, a in zip(cal["home_goals"], cal["away_goals"], strict=True)])

    cal_dc = fit_temperature(probs_dc, y)
    cal_ml = fit_temperature(probs_ml, y)
    cal_en = fit_temperature(probs_en, y)
    print(f"τ dc={cal_dc.temperature:.3f}  ml={cal_ml.temperature:.3f}  ens={cal_en.temperature:.3f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "asof": str(asof.date()),
        "n_cal": int(len(cal)),
        "alpha_dc": float(args.alpha_dc),
        "rho_dc": float(rho),
        "calibrators": {
            "dc": cal_dc.to_dict(),
            "ml": cal_ml.to_dict(),
            "ens": cal_en.to_dict(),
        },
    }, indent=2))
    print(f"saved → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
