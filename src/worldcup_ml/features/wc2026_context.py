"""Resolución de contexto físico/squad para fixtures del Mundial 2026.

Lee los CSVs en `data/reference/wc2026/`, computa altitud, distancia de viaje
(haversine) y descanso relativo. La capa de ajuste (`serve/wc2026_adjust.py`)
consume el `FixtureContext` resultante.

Cargas cacheadas con `lru_cache`; los tests pueden invalidar con `*.cache_clear()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import asin, cos, radians, sin, sqrt

import pandas as pd

from ..paths import reference_dir


def _wc_dir():
    return reference_dir() / "wc2026"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = radians(lat1), radians(lat2)
    dp = radians(lat2 - lat1)
    dl = radians(lon2 - lon1)
    a = sin(dp / 2) ** 2 + cos(p1) * cos(p2) * sin(dl / 2) ** 2
    return 2 * r * asin(sqrt(a))


@lru_cache(maxsize=1)
def load_venues() -> pd.DataFrame:
    return pd.read_csv(_wc_dir() / "wc2026_venues.csv")


@lru_cache(maxsize=1)
def load_squads() -> pd.DataFrame:
    return pd.read_csv(_wc_dir() / "wc2026_squad_snapshot.csv")


@lru_cache(maxsize=1)
def load_fixtures() -> pd.DataFrame:
    df = pd.read_csv(_wc_dir() / "wc2026_fixtures_context.csv")
    for col in ("match_date", "home_prev_match_date", "away_prev_match_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


@lru_cache(maxsize=1)
def squad_zscores() -> pd.DataFrame:
    """Z-score las métricas de squad sobre el universo del snapshot (in-sample)."""
    df = load_squads().set_index("team").copy()
    for col in ("squad_market_value_eur_m", "pct_top5_league", "avg_caps",
                "fifa_overall_avg"):
        if col not in df.columns:
            continue
        mu = df[col].mean()
        sd = df[col].std(ddof=0)
        df[f"z_{col}"] = (df[col] - mu) / (sd if sd > 0 else 1.0)
    return df


def clear_caches() -> None:
    """Para tests: fuerza recarga de los CSVs."""
    load_venues.cache_clear()
    load_squads.cache_clear()
    load_fixtures.cache_clear()
    squad_zscores.cache_clear()


@dataclass
class FixtureContext:
    altitude_m: float
    travel_km_home: float
    travel_km_away: float
    rest_days_home: float | None
    rest_days_away: float | None

    @property
    def travel_diff_km(self) -> float:
        return self.travel_km_away - self.travel_km_home

    @property
    def rest_days_diff(self) -> float:
        if self.rest_days_home is None or self.rest_days_away is None:
            return 0.0
        return float(self.rest_days_home - self.rest_days_away)


def _city_coords(city: str | None) -> tuple[float, float] | None:
    if city is None or (isinstance(city, float) and pd.isna(city)):
        return None
    venues = load_venues()
    hit = venues[venues["city"].str.casefold() == str(city).casefold()]
    if hit.empty:
        return None
    return float(hit["lat"].iloc[0]), float(hit["lon"].iloc[0])


def resolve_context(
    *,
    match_date: pd.Timestamp,
    venue_id: str,
    home_base_city: str | None = None,
    away_base_city: str | None = None,
    home_prev_match_date: pd.Timestamp | None = None,
    away_prev_match_date: pd.Timestamp | None = None,
) -> FixtureContext | None:
    """Construye un `FixtureContext` desde inputs crudos. None si venue desconocido."""
    venues = load_venues()
    v = venues[venues["venue_id"] == venue_id]
    if v.empty:
        return None
    v_lat = float(v["lat"].iloc[0])
    v_lon = float(v["lon"].iloc[0])
    altitude = float(v["altitude_m"].iloc[0])

    h_base = _city_coords(home_base_city)
    a_base = _city_coords(away_base_city)
    travel_h = _haversine_km(h_base[0], h_base[1], v_lat, v_lon) if h_base else 0.0
    travel_a = _haversine_km(a_base[0], a_base[1], v_lat, v_lon) if a_base else 0.0

    rest_h: float | None = None
    rest_a: float | None = None
    if home_prev_match_date is not None and pd.notna(home_prev_match_date):
        rest_h = float((pd.Timestamp(match_date) - pd.Timestamp(home_prev_match_date)).days)
    if away_prev_match_date is not None and pd.notna(away_prev_match_date):
        rest_a = float((pd.Timestamp(match_date) - pd.Timestamp(away_prev_match_date)).days)

    return FixtureContext(
        altitude_m=altitude,
        travel_km_home=travel_h,
        travel_km_away=travel_a,
        rest_days_home=rest_h,
        rest_days_away=rest_a,
    )


def resolve_from_fixtures_table(
    home: str, away: str, match_date: pd.Timestamp
) -> FixtureContext | None:
    """Busca el fixture en `wc2026_fixtures_context.csv` y resuelve su contexto."""
    fx = load_fixtures()
    md = pd.to_datetime(match_date)
    hit = fx[(fx["home_team"] == home) & (fx["away_team"] == away)
            & (fx["match_date"] == md)]
    if hit.empty:
        return None
    r = hit.iloc[0]
    return resolve_context(
        match_date=md,
        venue_id=r["venue_id"],
        home_base_city=r.get("home_base_city"),
        away_base_city=r.get("away_base_city"),
        home_prev_match_date=r.get("home_prev_match_date"),
        away_prev_match_date=r.get("away_prev_match_date"),
    )
