"""Pestaña Stats por país."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _data import AppContext
from _helpers import (
    dc_rank,
    goals_distribution,
    matches_last_year,
    recent_form_record,
    team_elo_timeseries,
    team_h2h,
    team_last_n,
    world_rank,
)
from _plots import plot_elo_history, plot_goals_hist


def _style_result(val: str) -> str:
    color = {"W": "#1a7f3722", "D": "#a07c0022", "L": "#a02c2c22"}.get(val, "")
    return f"background-color: {color}"


def render_country(ctx: AppContext) -> None:
    st.subheader("Stats por país")

    c1, c2 = st.columns(2)
    with c1:
        default = "Brazil" if "Brazil" in ctx.teams else ctx.teams[0]
        team = st.selectbox("Equipo", ctx.teams, index=ctx.teams.index(default))
    with c2:
        opp_choices = ["(ninguno)"] + [t for t in ctx.teams if t != team]
        opp_sel = st.selectbox("Comparar H2H vs (opcional)", opp_choices, index=0)
        opp = None if opp_sel == "(ninguno)" else opp_sel

    # KPI strip
    cur_elo_row = ctx.latest_elo[ctx.latest_elo["team"] == team]
    cur_elo = float(cur_elo_row["elo"].iloc[0]) if not cur_elo_row.empty else float("nan")
    rank, total = world_rank(team, ctx.latest_elo)
    rank_dc = dc_rank(team, ctx.dc)
    n_recent = matches_last_year(team, ctx.results, ctx.asof)
    form = recent_form_record(team, ctx.results)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ELO actual", f"{cur_elo:.0f}")
    k2.metric("Ranking mundial ELO", f"#{rank} / {total}")
    k3.metric("Partidos últimos 365d", n_recent)
    k4.metric("Forma últimos 10", form)

    # ELO history
    series = team_elo_timeseries(team, ctx.elo_snapshots)
    if series.empty:
        st.info("Sin datos ELO para este equipo.")
    else:
        st.plotly_chart(plot_elo_history(series, team, asof=ctx.asof),
                        width='stretch')

    # DC rank cards
    st.markdown("#### Fuerza según Dixon-Coles")
    d1, d2 = st.columns(2)
    if rank_dc["attack_rank"] is not None:
        d1.metric("Ataque (rank DC)",
                  f"#{rank_dc['attack_rank']} / {rank_dc['n_teams']}",
                  f"α = {rank_dc['attack']:+.3f}")
        d2.metric("Defensa (rank DC)",
                  f"#{rank_dc['defense_rank']} / {rank_dc['n_teams']}",
                  f"δ = {rank_dc['defense']:+.3f}")
    else:
        st.info(f"{team} no está en el universo DC (faltan partidos).")

    # Last-N table
    st.markdown("#### Últimos 10 partidos")
    last = team_last_n(team, ctx.results, 10)
    if last.empty:
        st.info("Sin partidos registrados.")
    else:
        styled = last.style.map(_style_result, subset=["Resultado"])
        st.dataframe(styled, hide_index=True, width='stretch')

    # Goals histogram
    st.markdown("#### Distribución de goles (historia completa)")
    gh = goals_distribution(team, ctx.results)
    if not gh.empty:
        st.plotly_chart(plot_goals_hist(gh, team), width='stretch')
        m1, m2 = st.columns(2)
        m1.metric("Goles a favor / partido", f"{gh['Goles a favor'].mean():.2f}")
        m2.metric("Goles en contra / partido", f"{gh['Goles en contra'].mean():.2f}")

    # WC2026 squad snapshot (si el equipo está clasificado)
    sq = ctx.wc_squads[ctx.wc_squads["team"] == team]
    if not sq.empty:
        st.markdown("#### 🇲🇽 Snapshot WC2026")
        r = sq.iloc[0]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Squad value", f"€{float(r['squad_market_value_eur_m']):,.0f} M")
        s2.metric("% top-5 league", f"{float(r['pct_top5_league']):.0f} %")
        s3.metric("Avg caps", f"{float(r['avg_caps']):.0f}")
        s4.metric("FIFA overall", f"{float(r['fifa_overall_avg']):.1f}")

    # H2H
    if opp is not None:
        st.markdown(f"#### Head-to-head: {team} vs {opp}")
        h2h_df, h2h_sum = team_h2h(team, opp, ctx.results)
        if h2h_df.empty:
            st.info("Sin partidos directos en el dataset.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Partidos", h2h_sum["n"])
            c2.metric(f"Victorias {team}", h2h_sum[f"wins_{team}"])
            c3.metric("Empates", h2h_sum["draws"])
            c4.metric(f"Victorias {opp}", h2h_sum[f"wins_{opp}"])
            st.caption(
                f"Goles totales — {team}: **{h2h_sum[f'gf_{team}']}**, "
                f"{opp}: **{h2h_sum[f'gf_{opp}']}**"
            )
            st.dataframe(h2h_df, hide_index=True, width='stretch')
