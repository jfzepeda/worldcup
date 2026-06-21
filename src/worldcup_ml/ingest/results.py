"""Conector de resultados internacionales.

Fuente: github.com/martj42/international_results (CSV crudo, sin auth).
Idempotente con caché local; re-descarga sólo si TTL vencido o `force=True`.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from ..logging_utils import get_logger
from ..paths import cache_dir, raw_dir

log = get_logger(__name__)

RESULTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
SHOOTOUTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"
)

# Refresco semanal — el dataset upstream se actualiza tras cada FIFA window.
DEFAULT_TTL_SECONDS = 7 * 24 * 3600


@dataclass(frozen=True)
class IngestReport:
    rows: int
    out_path: Path
    from_cache: bool


def _download(url: str, dst: Path, ttl: int, force: bool) -> bool:
    """Devuelve True si descargó (no usó caché)."""
    if not force and dst.exists() and (time.time() - dst.stat().st_mtime) < ttl:
        log.info("cache hit %s (age=%ds)", dst.name, int(time.time() - dst.stat().st_mtime))
        return False
    log.info("downloading %s", url)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(resp.content)
    log.info("wrote %s (%d bytes)", dst, len(resp.content))
    return True


def _stable_match_id(row: pd.Series) -> str:
    """ID determinista; sobrevive re-ingestas. Sin colisión razonable en ~50k partidos."""
    key = f"{row['match_date']}|{row['home_team']}|{row['away_team']}|{row['competition']}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


_STAGE_PATTERNS: list[tuple[str, str]] = [
    ("friendly", "friendly"),
    ("qualification", "qualifier"),
    ("qualifying", "qualifier"),
]
_KO_HINTS = {
    "final": "ko_final",
    "third-place": "ko_3rd",
    "third place": "ko_3rd",
    "semi-final": "ko_sf",
    "semifinal": "ko_sf",
    "quarter-final": "ko_qf",
    "quarterfinal": "ko_qf",
    "round of 16": "ko_r16",
    "round of 32": "ko_r32",
}


def _infer_stage(tournament: str) -> str:
    """Heurística sobre el campo `tournament`.

    El dataset martj42 NO trae una columna de fase explícita, sólo el nombre del torneo.
    En la fase de grupos de un Mundial la columna `tournament` dice "FIFA World Cup".
    No podemos distinguir grupos vs KO sólo con eso; el ingest etiqueta a "group" por
    defecto para torneos finales y los KO se derivan en una capa posterior cuando se
    conoce el bracket (o se anota a mano para el torneo en curso).
    """
    t = tournament.lower()
    for needle, label in _STAGE_PATTERNS:
        if needle in t:
            return label
    for needle, label in _KO_HINTS.items():
        if needle in t:
            return label
    # Por defecto, partidos de torneos no-eliminatorios → "group" si es un torneo final
    if any(k in t for k in ("world cup", "copa américa", "copa america", "euro", "afcon",
                            "asian cup", "nations league", "confederations cup", "gold cup")):
        return "group"
    return "other"


def ingest_results(*, force: bool = False, ttl: int = DEFAULT_TTL_SECONDS) -> IngestReport:
    """Descarga results.csv, normaliza, valida y persiste a Parquet inmutable."""
    cache = cache_dir()
    raw_csv = cache / "results.csv"
    from_cache = not _download(RESULTS_URL, raw_csv, ttl=ttl, force=force)

    df = pd.read_csv(raw_csv, parse_dates=["date"])
    df.columns = [c.strip() for c in df.columns]

    required = {"date", "home_team", "away_team", "home_score", "away_score",
                "tournament", "city", "country", "neutral"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"results.csv missing columns: {missing}")

    df = df.rename(columns={
        "date": "match_date",
        "home_score": "home_goals",
        "away_score": "away_goals",
        "tournament": "competition",
        "neutral": "neutral_venue",
        "country": "venue_country",
    })

    df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    df["neutral_venue"] = df["neutral_venue"].astype(bool)
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    df["competition"] = df["competition"].astype(str).str.strip()
    df["home_goals"] = df["home_goals"].astype("Int64")
    df["away_goals"] = df["away_goals"].astype("Int64")
    df["stage"] = df["competition"].map(_infer_stage)
    df["match_id"] = df.apply(_stable_match_id, axis=1)

    if df["match_id"].duplicated().any():
        dupes = df["match_id"].duplicated().sum()
        log.warning("%d duplicate match_ids — keeping first", dupes)
        df = df.drop_duplicates("match_id", keep="first")

    df = df.sort_values("match_date").reset_index(drop=True)

    out = raw_dir() / "results.parquet"
    df.to_parquet(out, index=False)
    log.info("wrote %s rows=%d range=%s..%s", out, len(df),
             df["match_date"].min(), df["match_date"].max())
    return IngestReport(rows=len(df), out_path=out, from_cache=from_cache)


def load_results(*, apply_stage_overrides: bool = True) -> pd.DataFrame:
    """Carga el Parquet ya ingestado. Lanza si no existe.

    Por defecto aplica overrides curados de `stage` desde
    `data/reference/tournaments/stage_windows.csv` (Mundiales, Euros, Copa América,
    AFCON, Asian Cup). Pasa `apply_stage_overrides=False` para obtener stages crudos.
    """
    p = raw_dir() / "results.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found — run `make ingest` first")
    df = pd.read_parquet(p)
    df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    if apply_stage_overrides:
        # Importación tardía para evitar ciclo features → ingest → features.
        from ..features.stage_override import apply_stage_overrides as _apply
        df = _apply(df)
    return df
