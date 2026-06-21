"""Pestaña 🎲 Simulación: Monte Carlo del Mundial 2026 + bracket schematic."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# scripts/ no está en sys.path por defecto: lo agrega el entry point.
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.simulate_wc2026 import simulate  # noqa: E402

from _data import AppContext

# ---------------------------------------------------------------------------
# Cache de la simulación
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _run_sim(n_sims: int, asof_iso: str, seed: int, with_ko: bool,
              max_goals: int) -> pd.DataFrame:
    return simulate(
        n_sims=n_sims,
        asof=pd.Timestamp(asof_iso),
        max_goals=max_goals,
        seed=seed,
        with_ko=with_ko,
    )


# ---------------------------------------------------------------------------
# Bracket helpers (mismas regex que el script)
# ---------------------------------------------------------------------------

_RE_GROUP_WINNER = re.compile(r"^Winner Group ([A-L])$")
_RE_GROUP_RUNNER = re.compile(r"^Runner-up Group ([A-L])$")
_RE_BEST_THIRD = re.compile(r"^3rd Group (.+)$")
_RE_R32_WINNER = re.compile(r"^Winner R32 Match (\d+)$")
_RE_R16_WINNER = re.compile(r"^Winner R16 Match (\d+)$")
_RE_QF_WINNER = re.compile(r"^Winner QF Match (\d+)$")
_RE_SF_WINNER = re.compile(r"^Winner SF Match (\d+)$")
_RE_SF_LOSER = re.compile(r"^Loser SF Match (\d+)$")


def _favorite_for_slot(slot: str, sim: pd.DataFrame,
                        r32_winner: dict[int, tuple[str, float]],
                        r16_winner: dict[int, tuple[str, float]],
                        qf_winner: dict[int, tuple[str, float]],
                        sf_winner: dict[int, tuple[str, float]],
                        ) -> tuple[str, float]:
    """(team, prob) más probable de ocupar `slot`. Inferido de los aggregates del sim."""
    m = _RE_GROUP_WINNER.match(slot)
    if m:
        g = m.group(1)
        sub = sim[sim["group"] == g]
        if sub.empty:
            return ("?", 0.0)
        top = sub.sort_values("P_1st", ascending=False).iloc[0]
        return (top["team"], float(top["P_1st"]))
    m = _RE_GROUP_RUNNER.match(slot)
    if m:
        g = m.group(1)
        sub = sim[sim["group"] == g].assign(p2=lambda d: d["P_top2"] - d["P_1st"])
        if sub.empty:
            return ("?", 0.0)
        top = sub.sort_values("p2", ascending=False).iloc[0]
        return (top["team"], float(top["p2"]))
    m = _RE_BEST_THIRD.match(slot)
    if m:
        allowed = set(m.group(1).split("/"))
        sub = sim[sim["group"].isin(allowed)].assign(
            p3=lambda d: (d["P_advance"] - d["P_top2"]).clip(lower=0))
        if sub.empty:
            return ("?", 0.0)
        top = sub.sort_values("p3", ascending=False).iloc[0]
        return (top["team"], float(top["p3"]))
    m = _RE_R32_WINNER.match(slot)
    if m:
        return r32_winner.get(int(m.group(1)), ("?", 0.0))
    m = _RE_R16_WINNER.match(slot)
    if m:
        return r16_winner.get(int(m.group(1)), ("?", 0.0))
    m = _RE_QF_WINNER.match(slot)
    if m:
        return qf_winner.get(int(m.group(1)), ("?", 0.0))
    m = _RE_SF_WINNER.match(slot) or _RE_SF_LOSER.match(slot)
    if m:
        return sf_winner.get(int(m.group(1)), ("?", 0.0))
    return (slot, 1.0)


def _resolve_bracket(ko_fx: pd.DataFrame, sim: pd.DataFrame) -> list[dict]:
    """Para cada KO match en orden, calcula los dos slot-favorites y el winner-favorite.

    El winner-favorite se elige usando la probabilidad agregada del equipo de
    avanzar a la siguiente ronda (P_R16 para R32, P_QF para R16, etc.).
    """
    ko = ko_fx.sort_values("match_date").reset_index(drop=True)
    sim_idx = sim.set_index("team")

    r32_winner: dict[int, tuple[str, float]] = {}
    r16_winner: dict[int, tuple[str, float]] = {}
    qf_winner: dict[int, tuple[str, float]] = {}
    sf_winner: dict[int, tuple[str, float]] = {}

    rounds = ["R32", "R16", "QF", "SF", "Final"]
    # convencion: i in [0,16) R32 → match_num=73+i ; [16,24) R16 89-96 ; [24,28) QF 97-100 ; [28,30) SF 101-102 ; 30 final
    matches = []
    for i, row in ko.iterrows():
        if i < 16:
            rnd, match_num, prog_col = "R32", 73 + i, "P_R16"
        elif i < 24:
            rnd, match_num, prog_col = "R16", 89 + (i - 16), "P_QF"
        elif i < 28:
            rnd, match_num, prog_col = "QF", 97 + (i - 24), "P_SF"
        elif i < 30:
            rnd, match_num, prog_col = "SF", 101 + (i - 28), "P_Final"
        else:
            rnd, match_num, prog_col = "Final", 103, "P_Champion"

        home_fav = _favorite_for_slot(row["home_team"], sim, r32_winner,
                                       r16_winner, qf_winner, sf_winner)
        away_fav = _favorite_for_slot(row["away_team"], sim, r32_winner,
                                       r16_winner, qf_winner, sf_winner)

        # Ganador del partido = el de los dos con mayor probabilidad agregada de
        # llegar a la siguiente ronda (proxy: usa progress_col del sim).
        def _prog(team: str) -> float:
            if team in sim_idx.index and prog_col in sim_idx.columns:
                return float(sim_idx.at[team, prog_col])
            return 0.0
        if home_fav[0] == "?" and away_fav[0] == "?":
            winner = ("?", 0.0)
        elif home_fav[0] == "?":
            winner = away_fav
        elif away_fav[0] == "?":
            winner = home_fav
        else:
            ph, pa = _prog(home_fav[0]), _prog(away_fav[0])
            winner = home_fav if ph >= pa else away_fav
            winner = (winner[0], max(ph, pa))

        if rnd == "R32":
            r32_winner[match_num] = winner
        elif rnd == "R16":
            r16_winner[match_num] = winner
        elif rnd == "QF":
            qf_winner[match_num] = winner
        elif rnd == "SF":
            sf_winner[match_num] = winner

        matches.append({
            "round": rnd,
            "match_num": match_num,
            "date": pd.Timestamp(row["match_date"]).date(),
            "venue": row.get("venue_id", ""),
            "home_slot": row["home_team"],
            "away_slot": row["away_team"],
            "home_fav": home_fav[0], "home_fav_p": home_fav[1],
            "away_fav": away_fav[0], "away_fav_p": away_fav[1],
            "winner": winner[0], "winner_p": winner[1],
        })
    return matches


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _funnel_chart(sim: pd.DataFrame, top_n: int = 16) -> go.Figure:
    """Barras horizontales por equipo con P(R16/QF/SF/Final/Champion)."""
    df = sim.sort_values("P_Champion", ascending=False).head(top_n).iloc[::-1]
    rounds = [("P_R16", "R16", "#9ecae1"),
              ("P_QF", "QF", "#6baed6"),
              ("P_SF", "SF", "#4292c6"),
              ("P_Final", "Final", "#2171b5"),
              ("P_Champion", "Champion", "#08306b")]
    fig = go.Figure()
    for col, label, color in rounds:
        fig.add_trace(go.Bar(
            x=df[col], y=df["team"], orientation="h",
            name=label, marker_color=color,
            hovertemplate=f"%{{y}}<br>P({label}) = %{{x:.1%}}<extra></extra>",
        ))
    fig.update_layout(
        barmode="overlay",
        title=f"Top-{top_n} candidatos · probabilidad de alcanzar cada ronda",
        xaxis={"title": "Probabilidad", "tickformat": ".0%", "range": [0, 1]},
        yaxis={"title": ""},
        height=max(360, 28 * top_n),
        margin={"l": 140, "r": 20, "t": 60, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                "xanchor": "right", "x": 1},
    )
    return fig


def _bracket_figure(matches: list[dict]) -> go.Figure:
    """Renderiza un bracket horizontal con 5 columnas (R32 → Final)."""
    cols_by_round = {"R32": 0, "R16": 1, "QF": 2, "SF": 3, "Final": 4}
    counts = {"R32": 16, "R16": 8, "QF": 4, "SF": 2, "Final": 1}

    fig = go.Figure()
    box_h = 56
    box_w = 1.0
    col_gap = 0.45
    round_x_centers = {r: i * (box_w + col_gap) for r, i in cols_by_round.items()}

    # Y-spacing: cada ronda divide el alto total uniformemente.
    total_h = counts["R32"] * box_h * 1.15
    for rnd, n in counts.items():
        ys = []
        for k in range(n):
            ys.append(total_h - (k + 0.5) * (total_h / n))
        # Asigna a los matches de ese round
        rnd_matches = [m for m in matches if m["round"] == rnd]
        for y, m in zip(ys, rnd_matches):
            x = round_x_centers[rnd]
            color_home = "#1f77b4" if m["winner"] == m["home_fav"] else "#cccccc"
            color_away = "#1f77b4" if m["winner"] == m["away_fav"] else "#cccccc"
            # Recuadro home
            fig.add_shape(type="rect", x0=x - box_w / 2, x1=x + box_w / 2,
                          y0=y + 8, y1=y + 32,
                          line={"color": color_home, "width": 2},
                          fillcolor="rgba(31,119,180,0.10)"
                          if m["winner"] == m["home_fav"] else "rgba(0,0,0,0.02)")
            fig.add_annotation(x=x, y=y + 20, xref="x", yref="y",
                                text=f"<b>{m['home_fav']}</b>"
                                     f"  <span style='color:#888'>"
                                     f"{m['home_fav_p']:.0%}</span>",
                                showarrow=False, font={"size": 11})
            # Recuadro away
            fig.add_shape(type="rect", x0=x - box_w / 2, x1=x + box_w / 2,
                          y0=y - 32, y1=y - 8,
                          line={"color": color_away, "width": 2},
                          fillcolor="rgba(31,119,180,0.10)"
                          if m["winner"] == m["away_fav"] else "rgba(0,0,0,0.02)")
            fig.add_annotation(x=x, y=y - 20, xref="x", yref="y",
                                text=f"<b>{m['away_fav']}</b>"
                                     f"  <span style='color:#888'>"
                                     f"{m['away_fav_p']:.0%}</span>",
                                showarrow=False, font={"size": 11})
            fig.add_annotation(x=x, y=y - 38, xref="x", yref="y",
                                text=f"<span style='color:#999;font-size:9px'>"
                                     f"#{m['match_num']} · {m['date']}</span>",
                                showarrow=False)

    fig.update_xaxes(visible=False, range=[-0.7, len(cols_by_round) * (box_w + col_gap)])
    fig.update_yaxes(visible=False, range=[-20, total_h + 20])
    fig.update_layout(
        height=900, margin={"l": 10, "r": 10, "t": 80, "b": 10},
        title="Bracket schematic · ocupante más probable por slot (color = ganador esperado)",
        plot_bgcolor="white", showlegend=False,
    )
    # Headers
    for rnd, x in round_x_centers.items():
        fig.add_annotation(x=x, y=total_h + 12, xref="x", yref="y",
                            text=f"<b>{rnd}</b>", showarrow=False,
                            font={"size": 14, "color": "#333"})
    return fig


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def render_simulate(ctx: AppContext) -> None:
    st.subheader("Monte Carlo del Mundial 2026")
    st.caption("Cada simulación samplea cada partido de la matriz Dixon-Coles "
               "(point-in-time al cutoff), agrega standings de grupos, asigna "
               "los 8 mejores terceros y simula el bracket KO de extremo a extremo.")

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        n_sims = st.select_slider(
            "N sims", options=[500, 1000, 2500, 5000, 10000, 20000],
            value=2500,
            help="Más sims = mejor convergencia pero más lento (~0.5s/1000 sims).",
        )
    with c2:
        asof = st.date_input(
            "Cutoff de entrenamiento (asof)",
            value=pd.Timestamp("2026-06-11").date(),
            help="DC se ajusta con datos < esta fecha.",
        )
    with c3:
        seed = st.number_input("Semilla", value=42, min_value=0, step=1)
    with c4:
        with_ko = st.toggle("Simular bracket KO", value=True)

    if not st.button("Correr simulación", type="primary"):
        st.info("Pulsa **Correr simulación** para arrancar. La cache reutiliza "
                "resultados para los mismos inputs.")
        return

    with st.spinner(f"Simulando {n_sims:,} mundiales (DC fit + sampling)…"):
        sim = _run_sim(n_sims=n_sims, asof_iso=str(asof), seed=int(seed),
                        with_ko=with_ko, max_goals=8)

    # ===== Resumen =====
    if with_ko and "P_Champion" in sim.columns and sim["P_Champion"].sum() > 0:
        champ = sim.sort_values("P_Champion", ascending=False).iloc[0]
        runner = sim.sort_values("P_Champion", ascending=False).iloc[1]
        third = sim.sort_values("P_Champion", ascending=False).iloc[2]
        st.markdown("#### 🏆 Favoritos al título")
        c1, c2, c3 = st.columns(3)
        c1.metric(f"🥇 {champ['team']}", f"{champ['P_Champion']:.1%}",
                  delta=f"P(Final) {champ['P_Final']:.1%}")
        c2.metric(f"🥈 {runner['team']}", f"{runner['P_Champion']:.1%}",
                  delta=f"P(Final) {runner['P_Final']:.1%}")
        c3.metric(f"🥉 {third['team']}", f"{third['P_Champion']:.1%}",
                  delta=f"P(Final) {third['P_Final']:.1%}")

        st.markdown("#### 📈 Funnel · progresión por rondas")
        st.plotly_chart(_funnel_chart(sim, top_n=16), width='stretch')

    # ===== Bracket schematic =====
    if with_ko:
        st.markdown("#### 🗺️ Bracket schematic")
        st.caption("Cada slot muestra el equipo más probable que lo ocupe + su "
                   "probabilidad. El recuadro azul es el ganador esperado del "
                   "partido (favorito con mayor P de avanzar).")

        pattern = "|".join(("Winner", "Runner-up", "3rd Group", "Loser"))
        ko_fx = ctx.wc_fixtures.copy()
        ko_fx["match_date"] = pd.to_datetime(ko_fx["match_date"])
        ko_fx = ko_fx[
            ko_fx["home_team"].str.contains(pattern, case=False, na=False)
            | ko_fx["away_team"].str.contains(pattern, case=False, na=False)
        ]
        bracket = _resolve_bracket(ko_fx, sim)
        st.plotly_chart(_bracket_figure(bracket), width='stretch')

        # Final detail
        final = next((m for m in bracket if m["round"] == "Final"), None)
        if final:
            st.success(
                f"### 🏆 Predicción de la final\n"
                f"**{final['home_fav']}** ({final['home_fav_p']:.0%}) "
                f"vs **{final['away_fav']}** ({final['away_fav_p']:.0%})  →  "
                f"campeón esperado: **{final['winner']}** "
                f"({final['winner_p']:.0%} P_Champion)"
            )

    # ===== Tabla completa =====
    st.markdown("#### Tabla por equipo")
    pct_cols = [c for c in sim.columns if c.startswith("P_")]
    e_cols = [c for c in sim.columns if c.startswith("E[")]
    fmt = {c: "{:.1%}" for c in pct_cols} | {c: "{:.2f}" for c in e_cols}
    styled = (sim.sort_values(
                  "P_Champion" if with_ko else "P_advance", ascending=False)
                 .style.format(fmt)
                 .background_gradient(subset=pct_cols, cmap="Blues", vmin=0, vmax=1))
    st.dataframe(styled, hide_index=True, width='stretch')

    st.download_button(
        "⬇️ Descargar CSV",
        data=sim.to_csv(index=False).encode("utf-8"),
        file_name=f"wc2026_sim_{n_sims}sims_seed{seed}.csv",
        mime="text/csv",
    )

    # ===== Por grupo =====
    st.markdown("#### Standings esperados por grupo")
    cols_g = st.columns(3)
    for i, (g, sub) in enumerate(sim.groupby("group")):
        with cols_g[i % 3]:
            with st.expander(f"Grupo {g}", expanded=(i < 3)):
                tab = (sub[["team", "P_1st", "P_top2", "P_advance",
                            "E[pts]", "E[gd]"]]
                          .sort_values("P_advance", ascending=False))
                st.dataframe(
                    tab.style.format({
                        "P_1st": "{:.1%}", "P_top2": "{:.1%}",
                        "P_advance": "{:.1%}",
                        "E[pts]": "{:.2f}", "E[gd]": "{:+.2f}",
                    }).background_gradient(
                        subset=["P_advance"], cmap="Greens", vmin=0, vmax=1),
                    hide_index=True, width='stretch',
                )
