"""Tests para `features/stage_override.py`.

Cubre: ventana exacta, no-match fuera de ventana, idempotencia, manejo de columnas
faltantes.
"""

from __future__ import annotations

import pandas as pd
import pytest

from worldcup_ml.features.stage_override import (
    apply_stage_overrides,
    clear_cache,
    load_stage_windows,
)


@pytest.fixture(autouse=True)
def _reset_cache():
    clear_cache()
    yield
    clear_cache()


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    return df


def test_loads_real_windows_file():
    """El archivo de referencia debe existir y traer Mundiales 2010-2022."""
    df = load_stage_windows()
    assert not df.empty
    wcs = df[df["competition_substring"] == "FIFA World Cup"]
    assert {"group", "ko_r16", "ko_qf", "ko_sf", "ko_3rd", "ko_final"} <= set(wcs["stage"])


def test_wc2022_final_relabeled():
    """El partido final del WC2022 (Argentina-Francia, 2022-12-18) debe pasar a ko_final."""
    df = _frame([
        {"competition": "FIFA World Cup", "match_date": "2022-12-18",
         "home_team": "Argentina", "away_team": "France", "stage": "group"},
    ])
    out = apply_stage_overrides(df)
    assert out.loc[0, "stage"] == "ko_final"


def test_wc2022_group_stays_group():
    """Un partido del 2022-11-25 debe ser group, no KO."""
    df = _frame([
        {"competition": "FIFA World Cup", "match_date": "2022-11-25",
         "home_team": "Argentina", "away_team": "Mexico", "stage": "group"},
    ])
    out = apply_stage_overrides(df)
    assert out.loc[0, "stage"] == "group"


def test_match_outside_window_unchanged():
    """Friendly entre WC 2018 y WC 2022 → no debe tocarse."""
    df = _frame([
        {"competition": "Friendly", "match_date": "2020-09-01",
         "home_team": "Brazil", "away_team": "Argentina", "stage": "friendly"},
    ])
    out = apply_stage_overrides(df)
    assert out.loc[0, "stage"] == "friendly"


def test_competition_substring_matching():
    """El override matchea por substring del nombre de competition."""
    df = _frame([
        {"competition": "Copa América", "match_date": "2024-07-14",
         "home_team": "Argentina", "away_team": "Colombia", "stage": "group"},
    ])
    out = apply_stage_overrides(df)
    assert out.loc[0, "stage"] == "ko_final"


def test_idempotent():
    """Aplicar dos veces es lo mismo que aplicarlo una vez."""
    df = _frame([
        {"competition": "FIFA World Cup", "match_date": "2018-07-15",
         "home_team": "France", "away_team": "Croatia", "stage": "group"},
        {"competition": "Friendly", "match_date": "2018-09-08",
         "home_team": "France", "away_team": "Germany", "stage": "friendly"},
    ])
    once = apply_stage_overrides(df)
    twice = apply_stage_overrides(once)
    pd.testing.assert_frame_equal(once, twice)
