"""Interfaz para integrar xG team-level desde StatsBomb open data.

StatsBomb publica datos de torneos finales (no friendlies, no qualifiers) en:
  https://github.com/statsbomb/open-data

Cobertura relevante para internacionales masculinos:
- FIFA World Cup 2018 (64 partidos), 2022 (64 partidos)
- UEFA Euro 2020 (51), 2024 (51 — verificar al ingerir)
- Copa América 2024 (32)

Por qué este script es solo una interfaz:
- statsbombpy requiere instalar dep extra (pip install statsbombpy)
- Mapeo de equipos StatsBomb → martj42 requiere normalización (e.g.
  "USA" vs "United States", "Korea Republic" vs "South Korea")
- Cobertura limitada (~250 partidos de 49k) hace que el feature xG sea
  mayoritariamente missing — debe tratarse como opcional en feature engineering

Schema persistido en `data/raw/statsbomb_xg.parquet`:
    match_date, home_team, away_team, competition,
    xg_home, xg_away, shots_home, shots_away,
    shots_on_target_home, shots_on_target_away

Usage (cuando esté listo):
    pip install statsbombpy
    uv run python scripts/import_statsbomb.py
    uv run python scripts/import_statsbomb.py --aliases data/reference/sb_aliases.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Competiciones StatsBomb relevantes (competition_id, season_id).
# Verificar con sb.competitions() antes de usar.
TARGET_COMPETITIONS = [
    ("FIFA World Cup", "2018"),
    ("FIFA World Cup", "2022"),
    ("UEFA Euro", "2020"),
    ("UEFA Euro", "2024"),
    ("Copa America", "2024"),
]

# Aliases default — extender con --aliases custom.json si hace falta.
DEFAULT_TEAM_ALIASES = {
    "United States": "United States",  # passthrough
    "USA": "United States",
    "Korea Republic": "South Korea",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
    "Ivory Coast": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Iran": "Iran",
    "Russia": "Russia",
}


def _try_import_statsbombpy():
    try:
        from statsbombpy import sb  # type: ignore
        return sb
    except ImportError:
        return None


def fetch_xg_team_level(sb, aliases: dict) -> pd.DataFrame:
    """Extrae xG agregado por (match, team) desde StatsBomb."""
    comps = sb.competitions()
    rows = []
    for name, season in TARGET_COMPETITIONS:
        sub = comps[(comps["competition_name"] == name) &
                    (comps["season_name"].astype(str) == season)]
        if sub.empty:
            print(f"WARN: {name} {season} not in StatsBomb competitions", file=sys.stderr)
            continue
        comp_id = int(sub["competition_id"].iloc[0])
        season_id = int(sub["season_id"].iloc[0])
        matches = sb.matches(competition_id=comp_id, season_id=season_id)
        for _, m in matches.iterrows():
            try:
                events = sb.events(match_id=int(m["match_id"]))
            except Exception as e:
                print(f"WARN: skip match {m['match_id']}: {e}", file=sys.stderr)
                continue
            shots = events[events["type"] == "Shot"].copy()
            if shots.empty:
                continue
            # xG por team usando expected_goals (StatsBomb llama a la col 'shot_statsbomb_xg').
            xg_col = "shot_statsbomb_xg"
            if xg_col not in shots.columns:
                continue
            agg = shots.groupby("team").agg(
                xg=(xg_col, "sum"),
                shots=("type", "count"),
                shots_on_target=("shot_outcome",
                                 lambda s: int((s == "Goal").sum()
                                                + (s == "Saved").sum())),
            ).reset_index()
            home, away = m["home_team"], m["away_team"]
            home_can = aliases.get(home, home)
            away_can = aliases.get(away, away)
            xg_h = float(agg.loc[agg["team"] == home, "xg"].sum())
            xg_a = float(agg.loc[agg["team"] == away, "xg"].sum())
            sh_h = int(agg.loc[agg["team"] == home, "shots"].sum())
            sh_a = int(agg.loc[agg["team"] == away, "shots"].sum())
            sot_h = int(agg.loc[agg["team"] == home, "shots_on_target"].sum())
            sot_a = int(agg.loc[agg["team"] == away, "shots_on_target"].sum())
            rows.append({
                "match_date": pd.to_datetime(m["match_date"]).date(),
                "home_team": home_can,
                "away_team": away_can,
                "competition": name,
                "xg_home": xg_h, "xg_away": xg_a,
                "shots_home": sh_h, "shots_away": sh_a,
                "shots_on_target_home": sot_h, "shots_on_target_away": sot_a,
            })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aliases", type=str, default=None,
                    help="JSON con mapping equipo StatsBomb → martj42 canonical")
    ap.add_argument("--out", type=str, default="data/raw/statsbomb_xg.parquet")
    args = ap.parse_args()

    sb = _try_import_statsbombpy()
    if sb is None:
        print("ERROR: statsbombpy not installed. Run: pip install statsbombpy",
              file=sys.stderr)
        return 2

    aliases = dict(DEFAULT_TEAM_ALIASES)
    if args.aliases:
        aliases.update(json.loads(Path(args.aliases).read_text()))

    df = fetch_xg_team_level(sb, aliases)
    if df.empty:
        print("no rows fetched", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"saved {len(df)} rows → {out}")
    print(f"date range: {df['match_date'].min()} .. {df['match_date'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
