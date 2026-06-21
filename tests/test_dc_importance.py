"""Tests para importance weighting en Dixon-Coles."""

from __future__ import annotations

import pandas as pd
import pytest

from worldcup_ml.models.dixon_coles import (
    FitConfig,
    _importance_weight,
    fit,
)


@pytest.mark.parametrize(
    "competition,expected_tier",
    [
        ("FIFA World Cup", 1.0),
        ("FIFA World Cup qualification", 0.6),
        ("Copa América", 0.85),
        ("UEFA Euro 2024", 0.85),
        ("UEFA Nations League", 0.6),
        ("Friendly", 0.3),
        ("Some random tournament", 0.5),
    ],
)
def test_importance_weight_by_tier(competition: str, expected_tier: float) -> None:
    assert _importance_weight(competition) == pytest.approx(expected_tier)


def _make_synthetic_matches(n: int = 200, *, importance_diff: bool = False) -> pd.DataFrame:
    """200 partidos sintéticos: A vs B mitad y mitad, todos a final de 2024.

    Si importance_diff=True: 100 friendlies en los que A pierde + 100 WC en los que A gana.
    Si importance_weighting ON, el ataque de A debe ser MAYOR (porque WC pesa más).
    """
    rows = []
    dates = pd.date_range("2023-01-01", "2024-12-01", periods=n)
    for i, d in enumerate(dates):
        if importance_diff and i < n // 2:
            comp = "Friendly"
            home, away = "A", "B"
            hg, ag = 0, 2  # A pierde
        else:
            comp = "FIFA World Cup"
            home, away = "A", "B"
            hg, ag = 3, 0  # A gana
        rows.append({
            "match_id": f"m{i}",
            "match_date": d.date(),
            "competition": comp,
            "stage": "group",
            "home_team": home,
            "away_team": away,
            "neutral_venue": False,
            "home_goals": hg,
            "away_goals": ag,
            "is_host_home": False,
            "is_host_away": False,
            "elo_home": 1500.0,
            "elo_away": 1500.0,
            "elo_diff": 0.0,
            "gf_home_roll": 0.0,
            "ga_home_roll": 0.0,
            "gf_away_roll": 0.0,
            "ga_away_roll": 0.0,
            "ppg_home_roll": 0.0,
            "ppg_away_roll": 0.0,
            "matches_home_seen": 0,
            "matches_away_seen": 0,
            "rest_days_home": 30,
            "rest_days_away": 30,
            "congestion_home": 0,
            "congestion_away": 0,
            "h2h_home_winrate": 0.5,
            "h2h_n": 0,
        })
    return pd.DataFrame(rows)


def test_importance_weighting_changes_fit() -> None:
    """Con el dataset mixto WC/Friendly, importance ON debe favorecer la señal de WC."""
    features = _make_synthetic_matches(importance_diff=True)

    cfg_on = FitConfig(half_life_days=10000, min_team_matches=2,
                       train_lookback_years=None, max_iter=50, verbose=False,
                       importance_weighting=True)
    cfg_off = FitConfig(half_life_days=10000, min_team_matches=2,
                        train_lookback_years=None, max_iter=50, verbose=False,
                        importance_weighting=False)

    params_on = fit(features, config=cfg_on)
    params_off = fit(features, config=cfg_off)
    i_a = params_on.team_index["A"]
    # Con importance ON: WC pesa más → ataque de A más alto (A gana en WC).
    assert params_on.attack[i_a] > params_off.attack[i_a]


def test_importance_default_off() -> None:
    """FitConfig() default mantiene importance_weighting=False (decisión empírica WF).
    Activarlo explícitamente cuando se quiera priorizar WC."""
    cfg = FitConfig()
    assert cfg.importance_weighting is False
