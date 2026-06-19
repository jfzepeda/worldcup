"""Validación walk-forward para Dixon-Coles.

Para cada fecha-corte t: entrena con todo lo anterior a t, predice los partidos del bloque
[t, t+horizon] y agrega métricas. Reporta RPS, Brier, log-loss medios y ECE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from ..models.dixon_coles import DCParams, FitConfig, fit, result_probs, score_matrix
from .metrics import brier_multiclass, ece, encode_result, log_loss_multiclass, rps

log = get_logger(__name__)


@dataclass
class WFResult:
    fold: int
    cutoff: pd.Timestamp
    n_eval: int
    rps_mean: float
    brier_mean: float
    log_loss_mean: float
    ece_home: float
    ece_away: float


def predict_probs(params: DCParams, features: pd.DataFrame) -> np.ndarray:
    """Devuelve P(W/D/L) para cada fila de `features`. Filas con equipos desconocidos
    quedan con probabilidades uniformes (1/3) como fallback honesto."""
    lam, mu = params.lambda_mu(
        features["home_team"].tolist(),
        features["away_team"].tolist(),
        features["neutral_venue"].astype(bool).to_numpy(),
    )
    out = np.zeros((len(features), 3))
    for i, (l, m) in enumerate(zip(lam, mu, strict=True)):
        mat = score_matrix(l, m, params.rho)
        r = result_probs(mat)
        out[i, 0] = r["home_win"]
        out[i, 1] = r["draw"]
        out[i, 2] = r["away_win"]
    return out


def walk_forward(
    features: pd.DataFrame,
    *,
    cutoffs: list[pd.Timestamp],
    horizon_days: int = 365,
    config: FitConfig | None = None,
) -> pd.DataFrame:
    """Entrena en [-inf, cutoff_i) y evalúa en [cutoff_i, cutoff_i + horizon)."""
    cfg = config or FitConfig(verbose=False)
    features = features.copy()
    features["match_date"] = pd.to_datetime(features["match_date"])

    rows = []
    for i, cutoff in enumerate(cutoffs):
        train = features[features["match_date"] < cutoff].dropna(
            subset=["home_goals", "away_goals"])
        end = cutoff + pd.Timedelta(days=horizon_days)
        test = features[(features["match_date"] >= cutoff) & (features["match_date"] < end)
                        ].dropna(subset=["home_goals", "away_goals"])
        if len(test) == 0:
            log.info("fold %d: cutoff=%s empty test, skip", i, cutoff.date())
            continue
        log.info("fold %d: cutoff=%s train=%d test=%d", i, cutoff.date(), len(train), len(test))
        params = fit(train, asof=cutoff, config=cfg)
        probs = predict_probs(params, test)
        y = np.array([encode_result(int(h), int(a))
                      for h, a in zip(test["home_goals"], test["away_goals"], strict=True)])
        rps_v = rps(probs, y)
        br_v = brier_multiclass(probs, y)
        ll_v = log_loss_multiclass(probs, y)
        rows.append(WFResult(
            fold=i,
            cutoff=cutoff,
            n_eval=len(test),
            rps_mean=float(rps_v.mean()),
            brier_mean=float(br_v.mean()),
            log_loss_mean=float(ll_v.mean()),
            ece_home=ece(probs, y, klass=0),
            ece_away=ece(probs, y, klass=2),
        ).__dict__)
    return pd.DataFrame(rows)
