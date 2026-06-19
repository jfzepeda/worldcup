"""Feature store point-in-time.

Construye, para cada partido del dataset, una fila de features que usan **exclusivamente**
información disponible antes del kickoff. Se itera en orden cronológico estricto.

Features producidas:
- elo_home, elo_away, elo_diff
- gf_*_roll, ga_*_roll, ppg_*_roll  (forma rolling ventana N=10)
- matches_*_seen                    (cuántos partidos previos hay en la ventana — para shrinkage)
- rest_days_*                       (días desde el último partido del equipo)
- congestion_*                      (nº de partidos en los últimos 30 días)
- h2h_home_winrate, h2h_n           (winrate del 'home_team' contra el 'away_team' en los últimos 5)
- is_host_home, is_host_away        (cuando se conoce; default False — set externamente para fixtures)
- neutral_venue, stage              (passthrough)

Garantía point-in-time: en la iteración, cada partido obtiene su snapshot ANTES de actualizar
las estructuras con su resultado. El test `tests/test_no_leakage.py` lo verifica.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque

import pandas as pd

from ..logging_utils import get_logger
from .elo import compute_elo_snapshots

log = get_logger(__name__)

ROLL_WINDOW = 10        # nº de partidos previos en el rolling de forma
CONGESTION_DAYS = 30    # ventana para `congestion_*`
H2H_WINDOW = 5          # nº de enfrentamientos directos previos a considerar


@dataclass
class _TeamHistory:
    """Histórico mínimo necesario por equipo para construir features rolling."""

    last_dates: Deque[pd.Timestamp]                  # fechas de los últimos partidos
    last_results: Deque[tuple[int, int]]             # (gf, ga) últimos N partidos
    last_played: pd.Timestamp | None                 # última fecha jugada (para rest_days)


def _new_history() -> _TeamHistory:
    return _TeamHistory(
        last_dates=deque(maxlen=64),  # holgura para congestion_30d
        last_results=deque(maxlen=ROLL_WINDOW),
        last_played=None,
    )


def _roll_stats(hist: _TeamHistory) -> tuple[float, float, float, int]:
    """gf_roll, ga_roll, ppg_roll, n a partir del deque."""
    n = len(hist.last_results)
    if n == 0:
        return 0.0, 0.0, 0.0, 0
    gf = sum(r[0] for r in hist.last_results) / n
    ga = sum(r[1] for r in hist.last_results) / n
    points = sum(3 if r[0] > r[1] else (1 if r[0] == r[1] else 0) for r in hist.last_results)
    ppg = points / n
    return gf, ga, ppg, n


def _congestion(hist: _TeamHistory, today: pd.Timestamp) -> int:
    """Nº de partidos en (today-CONGESTION_DAYS, today)."""
    thresh = today - pd.Timedelta(days=CONGESTION_DAYS)
    # last_dates está en orden cronológico (append-only); cuenta desde el final.
    count = 0
    for d in reversed(hist.last_dates):
        if d > thresh:
            count += 1
        else:
            break
    return count


def _rest_days(hist: _TeamHistory, today: pd.Timestamp, default: int = 30) -> int:
    if hist.last_played is None:
        return default
    return int((today - hist.last_played).days)


def _shrunk_h2h(h2h_results: Deque[int], prior: float = 0.5, k: int = 5) -> tuple[float, int]:
    """Winrate H2H con shrinkage hacia el prior 0.5.

    rate = (sum(W) + k*prior) / (n + k)
    """
    n = len(h2h_results)
    s = sum(h2h_results)
    rate = (s + k * prior) / (n + k)
    return rate, n


def build_features(
    results: pd.DataFrame,
    *,
    host_overrides: dict[str, set[str]] | None = None,
) -> pd.DataFrame:
    """Construye el feature store point-in-time.

    Args:
        results: DataFrame canónico de partidos (incluye fixtures futuros con goles NaN).
        host_overrides: opcional. Mapa `competition -> set(host_team)` para marcar
            `is_host_*` cuando un equipo juega en su propio país. Por defecto, vacío.

    Returns:
        DataFrame de features (ver `schema.FeatureRow`).
    """
    host_overrides = host_overrides or {}

    # ELO snapshots vienen pre-computados → merge por match_id.
    elo = compute_elo_snapshots(results)
    df = results.merge(elo, on="match_id", how="left", validate="one_to_one")
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values("match_date", kind="mergesort").reset_index(drop=True)

    hist: dict[str, _TeamHistory] = defaultdict(_new_history)
    h2h: dict[tuple[str, str], Deque[int]] = defaultdict(lambda: deque(maxlen=H2H_WINDOW))

    rows = []
    for r in df.itertuples(index=False):
        home, away, today = r.home_team, r.away_team, r.match_date

        # snapshot pre-kickoff
        hh, ha = hist[home], hist[away]
        gf_h, ga_h, ppg_h, n_h = _roll_stats(hh)
        gf_a, ga_a, ppg_a, n_a = _roll_stats(ha)
        rest_h = _rest_days(hh, today)
        rest_a = _rest_days(ha, today)
        cong_h = _congestion(hh, today)
        cong_a = _congestion(ha, today)

        # H2H key normalizada (orden alfabético) para acumular ambas perspectivas
        a, b = sorted([home, away])
        key = (a, b)
        # Cada entrada del deque es 1 si `a` ganó, 0 si perdió, 0.5 si empate.
        # Para reportarlo desde la perspectiva del 'home_team':
        if home == a:
            h2h_seq = h2h[key]
        else:
            h2h_seq = deque((1.0 - x for x in h2h[key]), maxlen=H2H_WINDOW)
        h2h_rate, h2h_n = _shrunk_h2h(h2h_seq)

        # Host status (default False — pueden setearse desde fuera)
        host_set = host_overrides.get(r.competition, set())
        is_host_home = home in host_set
        is_host_away = away in host_set

        rows.append({
            "match_id": r.match_id,
            "match_date": today.date(),
            "competition": r.competition,
            "stage": getattr(r, "stage", "other"),
            "home_team": home,
            "away_team": away,
            "neutral_venue": bool(r.neutral_venue),
            "is_host_home": is_host_home,
            "is_host_away": is_host_away,
            "elo_home": r.elo_home_pre,
            "elo_away": r.elo_away_pre,
            "elo_diff": r.elo_home_pre - r.elo_away_pre,
            "gf_home_roll": gf_h,
            "ga_home_roll": ga_h,
            "gf_away_roll": gf_a,
            "ga_away_roll": ga_a,
            "ppg_home_roll": ppg_h,
            "ppg_away_roll": ppg_a,
            "matches_home_seen": n_h,
            "matches_away_seen": n_a,
            "rest_days_home": rest_h,
            "rest_days_away": rest_a,
            "congestion_home": cong_h,
            "congestion_away": cong_a,
            "h2h_home_winrate": h2h_rate,
            "h2h_n": h2h_n,
            "home_goals": (None if pd.isna(r.home_goals) else int(r.home_goals)),
            "away_goals": (None if pd.isna(r.away_goals) else int(r.away_goals)),
        })

        # actualizar histórico (sólo si el partido se jugó)
        if pd.isna(r.home_goals) or pd.isna(r.away_goals):
            continue
        hg, ag = int(r.home_goals), int(r.away_goals)
        hh.last_dates.append(today)
        hh.last_results.append((hg, ag))
        hh.last_played = today
        ha.last_dates.append(today)
        ha.last_results.append((ag, hg))
        ha.last_played = today
        # H2H: registrar resultado desde la perspectiva del equipo `a` (orden alfabético)
        if home == a:
            outcome_for_a = 1.0 if hg > ag else (0.0 if hg < ag else 0.5)
        else:
            outcome_for_a = 1.0 if ag > hg else (0.0 if ag < hg else 0.5)
        h2h[key].append(outcome_for_a)

    out = pd.DataFrame(rows)
    log.info("built features: rows=%d teams=%d", len(out), out["home_team"].nunique())
    return out
