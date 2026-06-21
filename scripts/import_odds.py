"""Importa odds 1X2 desde CSV manual y los normaliza al esquema del benchmark.

Esquema requerido (case-insensitive en columnas):
    match_date     YYYY-MM-DD
    home_team      string canónico (martj42 names)
    away_team      string canónico
    odds_home      decimal cierre
    odds_draw      decimal cierre
    odds_away      decimal cierre

Si el CSV usa otros nombres de equipo, se puede pasar un mapping `--team-alias` JSON
(`{"alias": "canonical_name"}`).

Outputs:
- `data/raw/odds_close.parquet`  — consumido por `eval.benchmark_market`.
- Reporte de cobertura (qué partidos del feature store tienen odds match).

Sin credenciales, sin scraping. Diseñado para que el usuario suba el CSV manualmente.

Usage:
    uv run python scripts/import_odds.py path/to/odds.csv
    uv run python scripts/import_odds.py odds.csv --team-alias aliases.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from worldcup_ml.ingest.results import load_results
from worldcup_ml.paths import raw_dir


REQUIRED_COLS = {"match_date", "home_team", "away_team",
                 "odds_home", "odds_draw", "odds_away"}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    rename_map = {}
    # Tolerancia a nombres alternativos comunes en CSVs de mercado.
    aliases = {
        "date": "match_date",
        "home": "home_team",
        "away": "away_team",
        "1": "odds_home", "x": "odds_draw", "2": "odds_away",
        "ah": "odds_home", "ad": "odds_draw", "aa": "odds_away",
    }
    for k, v in aliases.items():
        if k in df.columns and v not in df.columns:
            rename_map[k] = v
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv", type=str)
    ap.add_argument("--team-alias", type=str, default=None,
                    help="JSON path: {'csv_team_name': 'canonical_name'}")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    df = _normalize_columns(df)
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        print(f"ERROR: missing columns: {missing}", file=sys.stderr)
        return 2

    df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    for c in ("odds_home", "odds_draw", "odds_away"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if args.team_alias:
        alias = json.loads(Path(args.team_alias).read_text())
        df["home_team"] = df["home_team"].replace(alias)
        df["away_team"] = df["away_team"].replace(alias)

    pre_n = len(df)
    df = df.dropna(subset=["odds_home", "odds_draw", "odds_away"])
    df = df[(df["odds_home"] > 1.01) & (df["odds_draw"] > 1.01) & (df["odds_away"] > 1.01)]
    print(f"rows: {pre_n} → {len(df)} (after dropping NaN / invalid odds)")

    # Cobertura vs results.parquet (informativa).
    try:
        results = load_results()
        joined = df.merge(results[["match_date", "home_team", "away_team", "match_id"]],
                          on=["match_date", "home_team", "away_team"], how="left")
        matched = joined["match_id"].notna().sum()
        print(f"coverage: {matched}/{len(df)} odds rows match a known fixture")
    except FileNotFoundError:
        print("(results.parquet no encontrado — skip coverage report)")

    out = Path(args.out or (raw_dir() / "odds_close.parquet"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"saved → {out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
