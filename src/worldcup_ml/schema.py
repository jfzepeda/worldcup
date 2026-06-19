"""Contratos de datos. Una fila = un partido."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Stage = Literal[
    "friendly",
    "qualifier",
    "group",
    "ko_r32",
    "ko_r16",
    "ko_qf",
    "ko_sf",
    "ko_3rd",
    "ko_final",
    "other",
]


class RawMatch(BaseModel):
    """Partido tal y como sale del ingest (sin features)."""

    match_id: str
    match_date: date
    competition: str
    stage: Stage = "other"
    home_team: str
    away_team: str
    neutral_venue: bool = False
    home_goals: int | None = None
    away_goals: int | None = None
    venue_country: str | None = None

    @field_validator("home_team", "away_team")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class FeatureRow(BaseModel):
    """Fila de feature store: identificadores + features point-in-time + target opcional."""

    match_id: str
    match_date: date
    competition: str
    stage: Stage
    home_team: str
    away_team: str
    neutral_venue: bool
    is_host_home: bool
    is_host_away: bool

    # ratings
    elo_home: float
    elo_away: float
    elo_diff: float

    # forma reciente (rolling pre-kickoff, ventana fija)
    gf_home_roll: float = Field(description="goles a favor rolling, perspectiva home")
    ga_home_roll: float
    gf_away_roll: float
    ga_away_roll: float
    ppg_home_roll: float
    ppg_away_roll: float
    matches_home_seen: int = Field(description="nº de partidos previos del equipo home en ventana")
    matches_away_seen: int

    # fatiga
    rest_days_home: int
    rest_days_away: int
    congestion_home: int = Field(description="partidos en los últimos 30 días")
    congestion_away: int

    # head-to-head (con shrinkage)
    h2h_home_winrate: float
    h2h_n: int

    # target — None en inferencia
    home_goals: int | None = None
    away_goals: int | None = None
