"""Benchmark del modelo contra cuotas de mercado (closing odds).

Espera un CSV con columnas: `match_id` (o `match_date,home_team,away_team`),
`odds_home, odds_draw, odds_away`, opcionalmente `home_goals, away_goals`.

Devuelve RPS del mercado (con overround removido) vs RPS del modelo, sobre el mismo set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from .metrics import deoverround_3way, encode_result, rps

log = get_logger(__name__)


@dataclass
class MarketBenchmark:
    n_matches: int
    rps_model: float
    rps_market: float
    delta: float  # negativo = modelo gana


def load_odds_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"odds_home", "odds_draw", "odds_away"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"odds CSV missing columns: {missing}")
    if "match_date" in df.columns:
        df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    return df


def evaluate_market_vs_model(
    odds: pd.DataFrame,
    model_probs: np.ndarray,
    y_true: np.ndarray,
) -> MarketBenchmark:
    """Args:
        odds: DataFrame con odds_home/draw/away alineadas en orden con model_probs.
        model_probs: shape (n, 3) en orden home/draw/away.
        y_true: shape (n,) en {0,1,2}.
    """
    market_p = deoverround_3way(
        odds["odds_home"].to_numpy(),
        odds["odds_draw"].to_numpy(),
        odds["odds_away"].to_numpy(),
    )
    rps_model = float(rps(model_probs, y_true).mean())
    rps_market = float(rps(market_p, y_true).mean())
    return MarketBenchmark(
        n_matches=len(y_true),
        rps_model=rps_model,
        rps_market=rps_market,
        delta=rps_model - rps_market,
    )
