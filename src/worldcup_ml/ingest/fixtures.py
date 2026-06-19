"""Fixtures pendientes del torneo en curso.

Estrategia honesta: el dataset upstream no tiene `kickoff timestamp` para partidos no
disputados. Mantenemos un CSV editable a mano en `data/raw/fixtures_pending.csv` y este
módulo lo lee. Esto evita una dependencia de API externa para el camino crítico.

Schema esperado:
    match_date, competition, stage, home_team, away_team, neutral_venue,
    is_host_home, is_host_away

Si el CSV no existe, devuelve DataFrame vacío.
"""

from __future__ import annotations

import pandas as pd

from ..logging_utils import get_logger
from ..paths import raw_dir

log = get_logger(__name__)

EXPECTED_COLS = [
    "match_date", "competition", "stage",
    "home_team", "away_team", "neutral_venue",
    "is_host_home", "is_host_away",
]


def load_pending_fixtures() -> pd.DataFrame:
    p = raw_dir() / "fixtures_pending.csv"
    if not p.exists():
        log.info("no pending fixtures file at %s", p)
        return pd.DataFrame(columns=EXPECTED_COLS)

    df = pd.read_csv(p, parse_dates=["match_date"])
    missing = set(EXPECTED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"fixtures_pending.csv missing columns: {missing}")

    df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    for col in ("neutral_venue", "is_host_home", "is_host_away"):
        df[col] = df[col].astype(bool)
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    df["competition"] = df["competition"].astype(str).str.strip()
    df["stage"] = df["stage"].astype(str).str.strip()
    return df.sort_values("match_date").reset_index(drop=True)
