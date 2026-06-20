"""Helpers puros pandas para la pestaña de stats por país."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def team_elo_timeseries(team: str, _snapshots: pd.DataFrame) -> pd.DataFrame:
    """Serie cronológica de ELO pre-kickoff del equipo (todos los partidos)."""
    home = _snapshots[_snapshots["home_team"] == team][["match_date", "elo_home_pre"]] \
        .rename(columns={"elo_home_pre": "elo"})
    away = _snapshots[_snapshots["away_team"] == team][["match_date", "elo_away_pre"]] \
        .rename(columns={"elo_away_pre": "elo"})
    series = pd.concat([home, away], ignore_index=True)
    series["match_date"] = pd.to_datetime(series["match_date"])
    return series.sort_values("match_date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def team_last_n(team: str, _results: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    df = _results[(_results["home_team"] == team) | (_results["away_team"] == team)].copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.dropna(subset=["home_goals", "away_goals"])
    df = df.sort_values("match_date", ascending=False).head(n)

    def _row(r: pd.Series) -> dict:
        is_home = r["home_team"] == team
        opp = r["away_team"] if is_home else r["home_team"]
        gf = int(r["home_goals"]) if is_home else int(r["away_goals"])
        ga = int(r["away_goals"]) if is_home else int(r["home_goals"])
        result = "W" if gf > ga else ("D" if gf == ga else "L")
        return {
            "Fecha": r["match_date"].date(),
            "Sede": "Local" if is_home and not r["neutral_venue"] else
                    ("Neutral" if r["neutral_venue"] else "Visita"),
            "Rival": opp,
            "Marcador": f"{gf}-{ga}",
            "Resultado": result,
            "Competición": r["competition"],
        }
    return pd.DataFrame([_row(r) for _, r in df.iterrows()])


@st.cache_data(show_spinner=False)
def team_h2h(a: str, b: str, _results: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    mask = (((_results["home_team"] == a) & (_results["away_team"] == b)) |
            ((_results["home_team"] == b) & (_results["away_team"] == a)))
    df = _results[mask].dropna(subset=["home_goals", "away_goals"]).copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values("match_date", ascending=False)

    wins_a = draws = wins_b = 0
    gf_a = gf_b = 0
    rows = []
    for _, r in df.iterrows():
        if r["home_team"] == a:
            ga_, gb_ = int(r["home_goals"]), int(r["away_goals"])
        else:
            ga_, gb_ = int(r["away_goals"]), int(r["home_goals"])
        gf_a += ga_
        gf_b += gb_
        if ga_ > gb_:
            wins_a += 1
            res = a
        elif gb_ > ga_:
            wins_b += 1
            res = b
        else:
            draws += 1
            res = "Empate"
        rows.append({
            "Fecha": r["match_date"].date(),
            "Local": r["home_team"], "Visita": r["away_team"],
            "Marcador": f"{int(r['home_goals'])}-{int(r['away_goals'])}",
            "Ganador": res,
            "Competición": r["competition"],
        })
    summary = {
        "n": len(df),
        f"wins_{a}": wins_a,
        "draws": draws,
        f"wins_{b}": wins_b,
        f"gf_{a}": gf_a,
        f"gf_{b}": gf_b,
    }
    return pd.DataFrame(rows), summary


def dc_rank(team: str, dc) -> dict:
    """Ranking ataque y defensa del equipo en el universo DC."""
    if team not in dc.team_index:
        return {"attack": None, "defense": None,
                "attack_rank": None, "defense_rank": None,
                "n_teams": len(dc.teams)}
    i = dc.team_index[team]
    n = len(dc.teams)
    attack = float(dc.attack[i])
    defense = float(dc.defense[i])
    # Mayor attack = mejor; menor defense = mejor (defensa firme baja el μ rival).
    attack_rank = int((np.asarray(dc.attack) > attack).sum()) + 1
    defense_rank = int((np.asarray(dc.defense) < defense).sum()) + 1
    return {"attack": attack, "defense": defense,
            "attack_rank": attack_rank, "defense_rank": defense_rank,
            "n_teams": n}


@st.cache_data(show_spinner=False)
def goals_distribution(team: str, _results: pd.DataFrame) -> pd.DataFrame:
    df = _results[(_results["home_team"] == team) | (_results["away_team"] == team)].copy()
    df = df.dropna(subset=["home_goals", "away_goals"])
    is_home = df["home_team"] == team
    gf = np.where(is_home, df["home_goals"], df["away_goals"]).astype(int)
    ga = np.where(is_home, df["away_goals"], df["home_goals"]).astype(int)
    return pd.DataFrame({"Goles a favor": gf, "Goles en contra": ga})


def safe_for_bayes(team: str, ctx) -> bool:
    return team in ctx.bayes.team_index


def recent_form_record(team: str, results: pd.DataFrame, n: int = 10) -> str:
    last = team_last_n(team, results, n)
    if last.empty:
        return "—"
    w = (last["Resultado"] == "W").sum()
    d = (last["Resultado"] == "D").sum()
    l = (last["Resultado"] == "L").sum()
    return f"{w}W · {d}D · {l}L"


def world_rank(team: str, latest_elo: pd.DataFrame) -> tuple[int, int]:
    df = latest_elo.reset_index(drop=True)
    idx = df.index[df["team"] == team]
    if len(idx) == 0:
        return (0, len(df))
    return (int(idx[0]) + 1, len(df))


def matches_last_year(team: str, results: pd.DataFrame, asof: pd.Timestamp) -> int:
    cutoff = asof - pd.Timedelta(days=365)
    dates = pd.to_datetime(results["match_date"])
    mask = ((results["home_team"] == team) | (results["away_team"] == team)) & \
           (dates >= cutoff) & (dates <= asof)
    return int(results.dropna(subset=["home_goals"]).loc[mask].shape[0])
