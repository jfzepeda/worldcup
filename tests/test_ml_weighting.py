"""Tests para sample_weighting en ml_lambda."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from worldcup_ml.models.ml_lambda import _ml_sample_weight


def test_recent_high_tier_weighted_more_than_old_friendly() -> None:
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2024-12-01"]))
    comps = pd.Series(["Friendly", "FIFA World Cup"])
    w = _ml_sample_weight(dates, comps, asof=pd.Timestamp("2024-12-31"),
                          half_life_days=365, importance_weighting=True)
    assert w[1] > w[0] * 5    # mucho mayor


def test_importance_off_yields_pure_recency() -> None:
    dates = pd.Series(pd.to_datetime(["2024-12-30", "2024-12-30"]))
    comps = pd.Series(["Friendly", "FIFA World Cup"])
    w_off = _ml_sample_weight(dates, comps, asof=pd.Timestamp("2024-12-31"),
                              half_life_days=365, importance_weighting=False)
    np.testing.assert_allclose(w_off[0], w_off[1])


def test_recency_decays_to_half_at_half_life() -> None:
    """A `half_life_days` de distancia, peso = 0.5 (importance=1.0 para mantener limpio)."""
    dates = pd.Series(pd.to_datetime(["2024-01-01"]))
    comps = pd.Series(["FIFA World Cup"])    # importance = 1.0
    w = _ml_sample_weight(dates, comps, asof=pd.Timestamp("2025-01-01"),
                          half_life_days=365, importance_weighting=True)
    assert w[0] == pytest.approx(0.5, abs=0.01)


def test_today_weights_to_importance_value() -> None:
    dates = pd.Series(pd.to_datetime(["2024-12-31"]))
    comps = pd.Series(["Friendly"])
    w = _ml_sample_weight(dates, comps, asof=pd.Timestamp("2024-12-31"),
                          half_life_days=365, importance_weighting=True)
    assert w[0] == pytest.approx(0.3, abs=0.001)   # tier friendly
