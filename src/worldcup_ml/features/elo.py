"""ELO point-in-time, calculado iterando todos los partidos en orden cronológico.

Implementación basada en World Football Elo Ratings (eloratings.net), simplificada:

    expected_home = 1 / (1 + 10 ** ((elo_away - elo_home_eff) / 400))
    elo_home_eff  = elo_home + HOME_BONUS (si no neutral)
    G             = goal-difference multiplier
    delta         = K * G * (W - expected)

Inicial = 1500. K varía con la importancia de la competición.

Garantías:
- El snapshot por partido (`elo_home_pre`, `elo_away_pre`) se toma ANTES de aplicar el
  resultado del partido → point-in-time correcto por construcción.
- Determinista: dos llamadas con los mismos datos producen idénticos ratings.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from ..logging_utils import get_logger

log = get_logger(__name__)

INIT_RATING = 1500.0
HOME_BONUS = 100.0  # ventaja de campo en puntos ELO (ignorada si neutral_venue=True)

# K-factor por importancia. Mantiene la jerarquía clásica de eloratings.net.
_K_BY_TIER = {
    "world_cup": 60,
    "continental_final": 50,
    "continental_qualifier": 40,
    "wc_qualifier": 40,
    "nations_league": 40,
    "friendly": 20,
    "other": 30,
}


def _k_factor(competition: str) -> int:
    t = competition.lower()
    if "world cup" in t and "qualif" in t:
        return _K_BY_TIER["wc_qualifier"]
    if "world cup" in t:
        return _K_BY_TIER["world_cup"]
    if "nations league" in t:
        return _K_BY_TIER["nations_league"]
    if any(c in t for c in (
        "copa américa", "copa america", "uefa euro", "euro ",
        "afcon", "africa cup of nations", "asian cup", "gold cup",
        "ofc nations cup", "concacaf championship",
    )):
        # Distinguimos sub-fases:
        if "qualif" in t:
            return _K_BY_TIER["continental_qualifier"]
        return _K_BY_TIER["continental_final"]
    if "friendly" in t:
        return _K_BY_TIER["friendly"]
    return _K_BY_TIER["other"]


def _g_multiplier(goal_diff_abs: int) -> float:
    """Ajuste por margen, idéntico al de eloratings.net."""
    if goal_diff_abs <= 1:
        return 1.0
    if goal_diff_abs == 2:
        return 1.5
    return (11.0 + goal_diff_abs) / 8.0


def _expected(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


@dataclass
class EloState:
    """Estado vivo de ELO mientras se itera el dataset."""

    ratings: dict[str, float]
    last_played: dict[str, pd.Timestamp]

    @classmethod
    def empty(cls) -> EloState:
        return cls(ratings=defaultdict(lambda: INIT_RATING),
                   last_played=defaultdict(lambda: pd.NaT))

    def rating(self, team: str) -> float:
        return self.ratings[team]


def compute_elo_snapshots(results: pd.DataFrame) -> pd.DataFrame:
    """Itera resultados en orden cronológico y devuelve snapshots pre-kickoff.

    Args:
        results: DataFrame con columnas
            match_id, match_date, home_team, away_team,
            home_goals, away_goals, competition, neutral_venue.
            Filas sin home_goals/away_goals (NaN/None) se SALTAN al actualizar pero
            sí reciben snapshot — útil para fixtures futuros mezclados.

    Returns:
        DataFrame: match_id, elo_home_pre, elo_away_pre.
    """
    cols = {"match_id", "match_date", "home_team", "away_team",
            "home_goals", "away_goals", "competition", "neutral_venue"}
    missing = cols - set(results.columns)
    if missing:
        raise ValueError(f"compute_elo_snapshots: missing columns {missing}")

    df = results.sort_values("match_date", kind="mergesort").reset_index(drop=True)
    state = EloState.empty()

    snap_match_id: list[str] = []
    snap_home: list[float] = []
    snap_away: list[float] = []

    for row in df.itertuples(index=False):
        home, away = row.home_team, row.away_team
        elo_h = state.rating(home)
        elo_a = state.rating(away)

        snap_match_id.append(row.match_id)
        snap_home.append(elo_h)
        snap_away.append(elo_a)

        hg = row.home_goals
        ag = row.away_goals
        # Saltar partidos sin marcador (fixtures futuros)
        if pd.isna(hg) or pd.isna(ag):
            continue

        elo_h_eff = elo_h + (0.0 if row.neutral_venue else HOME_BONUS)
        exp_h = _expected(elo_h_eff, elo_a)

        if hg > ag:
            w_h = 1.0
        elif hg < ag:
            w_h = 0.0
        else:
            w_h = 0.5

        k = _k_factor(row.competition)
        g = _g_multiplier(abs(int(hg) - int(ag)))
        delta = k * g * (w_h - exp_h)

        state.ratings[home] = elo_h + delta
        state.ratings[away] = elo_a - delta
        state.last_played[home] = row.match_date
        state.last_played[away] = row.match_date

    out = pd.DataFrame({
        "match_id": snap_match_id,
        "elo_home_pre": snap_home,
        "elo_away_pre": snap_away,
    })
    log.info("computed ELO snapshots for %d matches; %d unique teams",
             len(out), len(state.ratings))
    return out


def latest_ratings(results: pd.DataFrame, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """Estado final del ELO tras procesar todos los partidos con match_date <= asof.

    Útil para inferencia de fixtures futuros (cuando se conoce el rating actual del
    equipo, pero no se ha jugado el partido).
    """
    df = results.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    if asof is not None:
        df = df[df["match_date"] <= pd.to_datetime(asof)]

    # Reutiliza el cómputo principal; descartamos los snapshots y nos quedamos con
    # el estado final reconstruyendo paso a paso.
    df = df.sort_values("match_date", kind="mergesort").reset_index(drop=True)
    state = EloState.empty()
    for row in df.itertuples(index=False):
        if pd.isna(row.home_goals) or pd.isna(row.away_goals):
            continue
        elo_h = state.rating(row.home_team)
        elo_a = state.rating(row.away_team)
        elo_h_eff = elo_h + (0.0 if row.neutral_venue else HOME_BONUS)
        exp_h = _expected(elo_h_eff, elo_a)
        w_h = 1.0 if row.home_goals > row.away_goals else (0.0 if row.home_goals < row.away_goals else 0.5)
        delta = _k_factor(row.competition) * _g_multiplier(
            abs(int(row.home_goals) - int(row.away_goals))) * (w_h - exp_h)
        state.ratings[row.home_team] = elo_h + delta
        state.ratings[row.away_team] = elo_a - delta

    return (pd.DataFrame({"team": list(state.ratings.keys()),
                          "elo": list(state.ratings.values())})
            .sort_values("elo", ascending=False)
            .reset_index(drop=True))
