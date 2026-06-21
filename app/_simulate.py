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
                        exclude: set[str] | None = None,
                        ) -> tuple[str, float]:
    """(team, prob) más probable de ocupar `slot`. Si `exclude` se pasa, omite
    a esos equipos (greedy assignment para evitar duplicados en R32)."""
    exclude = exclude or set()
    m = _RE_GROUP_WINNER.match(slot)
    if m:
        g = m.group(1)
        sub = sim[(sim["group"] == g) & (~sim["team"].isin(exclude))]
        if sub.empty:
            return ("?", 0.0)
        top = sub.sort_values("P_1st", ascending=False).iloc[0]
        return (top["team"], float(top["P_1st"]))
    m = _RE_GROUP_RUNNER.match(slot)
    if m:
        g = m.group(1)
        sub = (sim[(sim["group"] == g) & (~sim["team"].isin(exclude))]
                  .assign(p2=lambda d: d["P_top2"] - d["P_1st"]))
        if sub.empty:
            return ("?", 0.0)
        top = sub.sort_values("p2", ascending=False).iloc[0]
        return (top["team"], float(top["p2"]))
    m = _RE_BEST_THIRD.match(slot)
    if m:
        allowed = set(m.group(1).split("/"))
        sub = (sim[(sim["group"].isin(allowed)) & (~sim["team"].isin(exclude))]
                  .assign(p3=lambda d: (d["P_advance"] - d["P_top2"]).clip(lower=0)))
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


def _resolve_bracket(ko_fx: pd.DataFrame, sim: pd.DataFrame
                      ) -> tuple[list[dict], dict[int, tuple[int, int]]]:
    """Resuelve cada KO match a (home_fav, away_fav, winner_fav) y construye
    el árbol parent→(child_home, child_away) en `match_num` space.

    Devuelve `(matches, children_of_parent)`.
    """
    ko = ko_fx.sort_values("match_date").reset_index(drop=True)
    sim_idx = sim.set_index("team")

    r32_winner: dict[int, tuple[str, float]] = {}
    r16_winner: dict[int, tuple[str, float]] = {}
    qf_winner: dict[int, tuple[str, float]] = {}
    sf_winner: dict[int, tuple[str, float]] = {}

    children: dict[int, list[int]] = {}  # parent_num → [home_child_num, away_child_num]
    matches = []
    used_r32_teams: set[str] = set()  # evita duplicar equipos en slots R32

    def _child_num(slot: str) -> int | None:
        for pat in (_RE_R32_WINNER, _RE_R16_WINNER, _RE_QF_WINNER, _RE_SF_WINNER):
            mm = pat.match(slot)
            if mm:
                return int(mm.group(1))
        return None

    for i, row in ko.iterrows():
        # El 3rd-place playoff usa "Loser SF Match X" en sus slots → lo separamos.
        is_third = ("Loser" in str(row["home_team"])
                    or "Loser" in str(row["away_team"]))
        if i < 16:
            rnd, match_num, prog_col = "R32", 73 + i, "P_R16"
        elif i < 24:
            rnd, match_num, prog_col = "R16", 89 + (i - 16), "P_QF"
        elif i < 28:
            rnd, match_num, prog_col = "QF", 97 + (i - 24), "P_SF"
        elif i < 30:
            rnd, match_num, prog_col = "SF", 101 + (i - 28), "P_Final"
        elif is_third:
            rnd, match_num, prog_col = "Third", 999, "P_SF"
        else:
            rnd, match_num, prog_col = "Final", 103, "P_Champion"

        # En R32 los slots vienen de los grupos: aplicamos greedy para no
        # repetir el mismo equipo en múltiples slots (especialmente "3rd of X/Y/Z").
        excl = used_r32_teams if rnd == "R32" else None
        home_fav = _favorite_for_slot(row["home_team"], sim, r32_winner,
                                       r16_winner, qf_winner, sf_winner,
                                       exclude=excl)
        if rnd == "R32" and home_fav[0] != "?":
            used_r32_teams.add(home_fav[0])
        away_fav = _favorite_for_slot(row["away_team"], sim, r32_winner,
                                       r16_winner, qf_winner, sf_winner,
                                       exclude=used_r32_teams if rnd == "R32" else None)
        if rnd == "R32" and away_fav[0] != "?":
            used_r32_teams.add(away_fav[0])

        ch_h, ch_a = _child_num(row["home_team"]), _child_num(row["away_team"])
        if ch_h is not None and ch_a is not None:
            children[match_num] = [ch_h, ch_a]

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
            "round": rnd, "match_num": match_num,
            "date": pd.Timestamp(row["match_date"]).date(),
            "venue": row.get("venue_id", ""),
            "home_slot": row["home_team"], "away_slot": row["away_team"],
            "home_fav": home_fav[0], "home_fav_p": home_fav[1],
            "away_fav": away_fav[0], "away_fav_p": away_fav[1],
            "winner": winner[0], "winner_p": winner[1],
            "home_child": ch_h, "away_child": ch_a,
        })
    return matches, children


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


# ---------- Bracket: layout + render ---------------------------------------

# Colores (palette balanceada, no estridente)
_BRACKET_PALETTE = {
    "bg":            "#0e1117",  # fondo plotly oscuro (matchea Streamlit dark)
    "card_bg":       "#1c2330",
    "card_border":   "#2a3142",
    "winner_fill":   "#2563eb",  # azul vivo
    "winner_fill2":  "#1d4ed8",  # gradiente fin (no se ve, plotly no soporta — usado para hover)
    "winner_text":   "#ffffff",
    "loser_fill":    "#161b26",
    "loser_text":    "#6b7280",
    "neutral_text":  "#e5e7eb",
    "prob_text":     "#9ca3af",
    "meta_text":     "#4b5563",
    "connector":     "#3a4256",
    "header_bg":     "#1f2937",
    "header_text":   "#cbd5e1",
    "trophy":        "#f59e0b",
}


def _rounded_rect_path(x0: float, y0: float, x1: float, y1: float, r: float) -> str:
    """SVG path para un rectángulo con esquinas redondeadas (radio `r`)."""
    return (
        f"M {x0 + r},{y0} L {x1 - r},{y0} Q {x1},{y0} {x1},{y0 + r} "
        f"L {x1},{y1 - r} Q {x1},{y1} {x1 - r},{y1} "
        f"L {x0 + r},{y1} Q {x0},{y1} {x0},{y1 - r} "
        f"L {x0},{y0 + r} Q {x0},{y0} {x0 + r},{y0} Z"
    )


def _half_rounded_top(x0: float, y0: float, x1: float, y1: float, r: float) -> str:
    """Mitad superior con esquinas redondeadas arriba (la base queda recta)."""
    return (
        f"M {x0 + r},{y0} L {x1 - r},{y0} Q {x1},{y0} {x1},{y0 + r} "
        f"L {x1},{y1} L {x0},{y1} L {x0},{y0 + r} Q {x0},{y0} {x0 + r},{y0} Z"
    )


def _half_rounded_bottom(x0: float, y0: float, x1: float, y1: float, r: float) -> str:
    """Mitad inferior: base redondeada, top recto."""
    return (
        f"M {x0},{y0} L {x1},{y0} L {x1},{y1 - r} Q {x1},{y1} {x1 - r},{y1} "
        f"L {x0 + r},{y1} Q {x0},{y1} {x0},{y1 - r} L {x0},{y0} Z"
    )


def _compute_bracket_layout(
    matches: list[dict], children: dict[int, list[int]],
) -> dict[int, tuple[float, float]]:
    """Asigna (x, y) a cada match_num.

    Recorrido in-order desde el Final → R32 leaves obtiene el orden vertical
    correcto (los pairs que alimentan a un mismo padre quedan adyacentes,
    los conectores no se cruzan).
    """
    by_num = {m["match_num"]: m for m in matches}
    final_num = next((m["match_num"] for m in matches if m["round"] == "Final"), None)
    if final_num is None:
        return {}

    rounds_order = ["R32", "R16", "QF", "SF", "Final"]
    x_of_round = {r: i for i, r in enumerate(rounds_order)}

    # In-order DFS para obtener leaves (R32) en orden visual.
    leaves: list[int] = []

    def _dfs(num: int) -> None:
        kids = children.get(num)
        if not kids:
            leaves.append(num)
            return
        _dfs(kids[0])
        _dfs(kids[1])

    _dfs(final_num)

    # Y de cada leaf: equiespaciados, top→bottom
    leaf_y: dict[int, float] = {}
    n_leaves = len(leaves)
    spacing = 1.0  # unidad por slot
    for idx, leaf in enumerate(leaves):
        leaf_y[leaf] = (n_leaves - 1 - idx) * spacing  # invierte: top = primer leaf

    # Y de cada internal = midpoint de sus hijos
    y_of: dict[int, float] = dict(leaf_y)

    def _y(num: int) -> float:
        if num in y_of:
            return y_of[num]
        kids = children.get(num, [])
        ys = [_y(k) for k in kids]
        y_of[num] = sum(ys) / len(ys) if ys else 0.0
        return y_of[num]

    for m in matches:
        _y(m["match_num"])

    layout: dict[int, tuple[float, float]] = {}
    for m in matches:
        x = x_of_round.get(m["round"], 0)
        layout[m["match_num"]] = (float(x), float(y_of[m["match_num"]]))
    return layout


def _bracket_figure(matches: list[dict],
                     children: dict[int, list[int]]) -> go.Figure:
    """Bracket horizontal con cards redondeados, conectores L-shape y orden de
    árbol (los hijos quedan agrupados visualmente con su padre)."""
    if not matches:
        return go.Figure()

    # Excluye el 3rd-place playoff del bracket principal.
    matches = [m for m in matches if m["round"] != "Third"]

    layout = _compute_bracket_layout(matches, children)
    if not layout:
        return go.Figure()

    pal = _BRACKET_PALETTE
    by_num = {m["match_num"]: m for m in matches}

    # Geometría del card en unidades del axis (1 unidad y ≈ 1 slot)
    card_w = 0.78          # ancho del card (sobre 1.0 de gap)
    card_h_half = 0.42     # altura de CADA mitad (home/away) en unidades y
    corner_r = 0.10        # radio en y; al ser axis cuadrado se ve OK

    fig = go.Figure()

    # ---- Conectores L-shape (van detrás de las cards) ----
    for parent_num, kids in children.items():
        if parent_num not in layout:
            continue
        px, py = layout[parent_num]
        parent_left_x = px - card_w / 2
        for k in kids:
            if k not in layout:
                continue
            kx, ky = layout[k]
            child_right_x = kx + card_w / 2
            mid_x = (child_right_x + parent_left_x) / 2
            # Path L: child_right → mid_x (horiz) → mid_x at py (vert) → parent_left (horiz)
            fig.add_shape(
                type="path",
                path=(f"M {child_right_x},{ky} "
                      f"L {mid_x},{ky} "
                      f"L {mid_x},{py} "
                      f"L {parent_left_x},{py}"),
                line={"color": pal["connector"], "width": 1.6},
                layer="below",
            )

    # ---- Cards ----
    for m in matches:
        num = m["match_num"]
        x, y = layout[num]
        home_winner = (m["winner"] == m["home_fav"] and m["home_fav"] != "?")
        away_winner = (m["winner"] == m["away_fav"] and m["away_fav"] != "?")
        is_final = (m["round"] == "Final")

        x0, x1 = x - card_w / 2, x + card_w / 2
        y_top0, y_top1 = y, y + card_h_half          # home stripe
        y_bot0, y_bot1 = y - card_h_half, y          # away stripe

        # Top half (home)
        fig.add_shape(
            type="path",
            path=_half_rounded_top(x0, y_top0, x1, y_top1, corner_r),
            line={"color": pal["card_border"], "width": 0},
            fillcolor=pal["winner_fill"] if home_winner else pal["loser_fill"],
        )
        # Bottom half (away)
        fig.add_shape(
            type="path",
            path=_half_rounded_bottom(x0, y_bot0, x1, y_bot1, corner_r),
            line={"color": pal["card_border"], "width": 0},
            fillcolor=pal["winner_fill"] if away_winner else pal["loser_fill"],
        )
        # Separador fino
        fig.add_shape(
            type="line", x0=x0 + 0.04, x1=x1 - 0.04, y0=y, y1=y,
            line={"color": pal["card_border"], "width": 1},
        )
        # Borde general (rectángulo redondo completo, sin fill)
        fig.add_shape(
            type="path",
            path=_rounded_rect_path(x0, y_bot0, x1, y_top1, corner_r),
            line={"color": pal["card_border"], "width": 1.2},
            fillcolor="rgba(0,0,0,0)",
        )

        # Textos: nombre del equipo + probabilidad
        home_text_color = pal["winner_text"] if home_winner else pal["loser_text"]
        away_text_color = pal["winner_text"] if away_winner else pal["loser_text"]

        def _fmt_team(name: str, prob: float, color: str) -> str:
            short = name if len(name) <= 18 else name[:17] + "…"
            return (f"<span style='color:{color}'><b>{short}</b></span>  "
                    f"<span style='color:{pal['prob_text']};font-size:10px'>"
                    f"{prob*100:.0f}%</span>")

        fig.add_annotation(
            x=x, y=y + card_h_half / 2, xref="x", yref="y",
            text=_fmt_team(m["home_fav"], m["home_fav_p"], home_text_color),
            showarrow=False, font={"size": 12 if not is_final else 13},
        )
        fig.add_annotation(
            x=x, y=y - card_h_half / 2, xref="x", yref="y",
            text=_fmt_team(m["away_fav"], m["away_fav_p"], away_text_color),
            showarrow=False, font={"size": 12 if not is_final else 13},
        )
        # Meta: fecha + match num (debajo del card, muy sutil)
        fig.add_annotation(
            x=x, y=y_bot0 - 0.10, xref="x", yref="y",
            text=(f"<span style='color:{pal['meta_text']};font-size:9px'>"
                  f"#{num} · {m['date']}</span>"),
            showarrow=False,
        )

    # ---- Trofeo en el champion ----
    final_match = next((m for m in matches if m["round"] == "Final"), None)
    if final_match and final_match["winner"] not in (None, "?"):
        x, y = layout[final_match["match_num"]]
        fig.add_annotation(
            x=x + card_w / 2 + 0.55, y=y, xref="x", yref="y",
            text=(f"<span style='font-size:32px'>🏆</span><br>"
                  f"<span style='color:{pal['trophy']};font-size:13px'>"
                  f"<b>{final_match['winner']}</b></span><br>"
                  f"<span style='color:{pal['prob_text']};font-size:11px'>"
                  f"{final_match['winner_p']*100:.1f}% P_Champion</span>"),
            showarrow=False, align="center",
        )

    # ---- Headers de ronda ----
    n_leaves = sum(1 for m in matches if m["round"] == "R32")
    y_top = max(y for _, y in layout.values()) + card_h_half + 0.5
    for rnd in ("R32", "R16", "QF", "SF", "Final"):
        rnd_match = next((mm for mm in matches if mm["round"] == rnd), None)
        if rnd_match is None:
            continue
        rx, _ = layout[rnd_match["match_num"]]
        fig.add_shape(
            type="path",
            path=_rounded_rect_path(rx - 0.32, y_top - 0.18,
                                     rx + 0.32, y_top + 0.18, 0.10),
            line={"color": pal["card_border"], "width": 0},
            fillcolor=pal["header_bg"],
        )
        fig.add_annotation(
            x=rx, y=y_top, xref="x", yref="y",
            text=f"<span style='color:{pal['header_text']}'><b>{rnd}</b></span>",
            showarrow=False, font={"size": 12},
        )

    # ---- Layout final ----
    y_min = min(y for _, y in layout.values()) - card_h_half - 0.4
    y_max = y_top + 0.6
    x_max = max(x for x, _ in layout.values()) + 1.6  # espacio extra para el trofeo
    fig.update_xaxes(visible=False, range=[-0.6, x_max])
    fig.update_yaxes(visible=False, range=[y_min, y_max], scaleanchor=None)
    fig.update_layout(
        height=max(560, int(n_leaves * 42)),
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        plot_bgcolor=pal["bg"], paper_bgcolor=pal["bg"],
        showlegend=False,
    )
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
        bracket, children = _resolve_bracket(ko_fx, sim)
        st.plotly_chart(_bracket_figure(bracket, children), width='stretch')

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
