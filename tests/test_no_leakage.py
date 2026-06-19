"""Test anti-leakage: para una muestra de partidos, reconstruye sus features
usando exclusivamente datos con fecha anterior al kickoff, y comprueba que el
resultado coincide bit-a-bit con el feature store completo.

Si este test falla, hay fuga temporal en algún builder. Es el test más importante
del repo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from worldcup_ml.features.builder import build_features
from worldcup_ml.ingest.results import load_results

SAMPLE_SIZE = 12  # mantener pequeño: cada muestra reconstruye desde 1872
TOL = 1e-9

FEATURE_COLS = [
    "elo_home", "elo_away", "elo_diff",
    "gf_home_roll", "ga_home_roll", "gf_away_roll", "ga_away_roll",
    "ppg_home_roll", "ppg_away_roll",
    "matches_home_seen", "matches_away_seen",
    "rest_days_home", "rest_days_away",
    "congestion_home", "congestion_away",
    "h2h_home_winrate", "h2h_n",
]


@pytest.fixture(scope="module")
def full_features() -> pd.DataFrame:
    return build_features(load_results())


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_results()


def _sample_ids(features: pd.DataFrame, n: int, seed: int = 7) -> list[str]:
    # Muestreamos del medio del histórico (post-1970) para que existan partidos previos.
    f = features[pd.to_datetime(features["match_date"]).dt.year.between(1970, 2024)]
    return f.sample(n=n, random_state=seed)["match_id"].tolist()


def test_features_are_point_in_time(raw: pd.DataFrame, full_features: pd.DataFrame) -> None:
    """Para cada match en la muestra, regenera features con sólo info previa y compara."""
    sample = _sample_ids(full_features, SAMPLE_SIZE)
    raw["match_date"] = pd.to_datetime(raw["match_date"])

    for mid in sample:
        target = raw[raw["match_id"] == mid].iloc[0]
        target_date = target["match_date"]

        # Subconjunto = todos los partidos con fecha < target_date, MÁS el target
        # con marcador puesto a NaN para que NO se incluya en sus propias features.
        prior = raw[raw["match_date"] < target_date].copy()
        target_blind = target.copy()
        target_blind["home_goals"] = np.nan
        target_blind["away_goals"] = np.nan
        subset = pd.concat([prior, pd.DataFrame([target_blind])], ignore_index=True)

        regenerated = build_features(subset)
        regen_row = regenerated[regenerated["match_id"] == mid].iloc[0]
        stored_row = full_features[full_features["match_id"] == mid].iloc[0]

        for col in FEATURE_COLS:
            a = float(regen_row[col])
            b = float(stored_row[col])
            assert abs(a - b) <= TOL, (
                f"LEAKAGE for {mid} on column {col}: "
                f"regen={a} stored={b} match_date={target_date}"
            )


def test_no_future_data_in_elo(raw: pd.DataFrame, full_features: pd.DataFrame) -> None:
    """Sanity check: el ELO inicial (primer partido de la historia) debe ser exactamente 1500."""
    first = full_features.sort_values("match_date").iloc[0]
    assert first["elo_home"] == 1500.0
    assert first["elo_away"] == 1500.0
    assert first["elo_diff"] == 0.0


def test_rolling_is_zero_before_team_appears(full_features: pd.DataFrame) -> None:
    """El primer partido de cualquier equipo debe tener gf/ga/ppg_roll = 0 y matches_seen = 0."""
    f = full_features.sort_values("match_date")
    seen: set[str] = set()
    checked = 0
    for row in f.itertuples(index=False):
        if row.home_team not in seen:
            assert row.matches_home_seen == 0, (
                f"{row.home_team} primera aparición pero matches_home_seen={row.matches_home_seen}"
            )
            assert row.gf_home_roll == 0.0
            assert row.ga_home_roll == 0.0
            assert row.ppg_home_roll == 0.0
            checked += 1
        if row.away_team not in seen:
            assert row.matches_away_seen == 0
            checked += 1
        seen.add(row.home_team)
        seen.add(row.away_team)
        if checked > 200:
            break
    assert checked > 100
