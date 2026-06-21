"""Pestaña Mundial 2026: explora fixtures, sedes, snapshot de squad
y predicciones en batch con/sin la capa de ajuste post-hoc.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from worldcup_ml.serve.compare import compare_match
from worldcup_ml.serve.wc2026_adjust import AdjustCoefs

from _data import AppContext


# Modelo cuyas probas se muestran en la tabla. Ensemble es lo recomendado.
_PRIMARY_MODEL_PREFIX = "Ensemble"


def _predict_row(cmp_ctx, row: pd.Series, *, adjust: bool, coefs: AdjustCoefs,
                 calibrate: bool) -> dict:
    preds = compare_match(
        cmp_ctx,
        home=row["home_team"], away=row["away_team"],
        neutral=True,  # WC en sede compartida → tratamos como neutral
        is_host_home=row["home_team"] in {"United States", "Canada", "Mexico"},
        is_host_away=row["away_team"] in {"United States", "Canada", "Mexico"},
        ensemble_alpha=0.5,
        wc2026_adjust=adjust,
        wc2026_match_date=pd.Timestamp(row["match_date"]),
        wc2026_venue_id=row.get("venue_id"),
        wc2026_coefs=coefs if adjust else None,
        calibrate=calibrate,
    )
    p = next((x for x in preds if x.name.startswith(_PRIMARY_MODEL_PREFIX)), preds[-1])
    return {
        "fecha": pd.Timestamp(row["match_date"]).date().isoformat(),
        "local": row["home_team"],
        "visita": row["away_team"],
        "sede": row.get("venue_id", ""),
        "P(L)": p.p_home_win,
        "P(E)": p.p_draw,
        "P(V)": p.p_away_win,
        "E[G]": p.expected_goals,
        "O2.5": p.over_2_5,
        "top1": (f"{p.top_scorelines[0][0]}-{p.top_scorelines[0][1]}"
                  if p.top_scorelines else ""),
    }


@st.cache_data(show_spinner="Prediciendo fixtures…")
def _predict_fixtures(_cmp_ctx, fixtures: pd.DataFrame, adjust: bool,
                       calibrate: bool, coefs_payload: tuple) -> pd.DataFrame:
    # cmp_ctx no es hasheable → underscore. Las coefs viajan como tupla.
    coefs = AdjustCoefs(*coefs_payload) if adjust else AdjustCoefs()
    rows = [_predict_row(_cmp_ctx, r, adjust=adjust, coefs=coefs, calibrate=calibrate)
             for _, r in fixtures.iterrows()]
    return pd.DataFrame(rows)


def _style_probs(df: pd.DataFrame) -> "pd.io.formats.style.Styler":
    fmt = {"P(L)": "{:.1%}", "P(E)": "{:.1%}", "P(V)": "{:.1%}",
           "E[G]": "{:.2f}", "O2.5": "{:.1%}"}
    return (df.style
              .format(fmt)
              .background_gradient(subset=["P(L)"], cmap="Greens", vmin=0, vmax=1)
              .background_gradient(subset=["P(V)"], cmap="Reds", vmin=0, vmax=1)
              .background_gradient(subset=["E[G]"], cmap="Blues"))


def render_wc2026(ctx: AppContext) -> None:
    st.subheader("Mundial 2026 — fixtures, sedes y predicciones en batch")

    if ctx.wc_fixtures.empty:
        st.warning("No hay `data/reference/wc2026/wc2026_fixtures_context.csv` cargado.")
        return

    fx = ctx.wc_fixtures.copy()
    fx["match_date"] = pd.to_datetime(fx["match_date"])
    fx = fx.sort_values("match_date").reset_index(drop=True)

    # ===== Controles =====
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        date_min = fx["match_date"].min().date()
        date_max = fx["match_date"].max().date()
        rng = st.date_input(
            "Rango de fechas",
            value=(date_min, date_max),
            min_value=date_min, max_value=date_max,
        )
    with c2:
        team_filter = st.selectbox(
            "Filtrar por equipo",
            ["(todos)"] + ctx.wc_teams(),
        )
    with c3:
        adjust = st.toggle(
            "Ajuste WC2026",
            value=True,
            help=("Compara las probabilidades con/sin la capa post-hoc "
                  "(squad · altitud · viaje · descanso)."),
        )
    with c4:
        calibrate = st.toggle(
            "Calibrar probas",
            value=True,
            help="Aplica isotonic calibrator a las probas W/D/L.",
        )

    if isinstance(rng, tuple) and len(rng) == 2:
        d0, d1 = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
        fx = fx[(fx["match_date"] >= d0) & (fx["match_date"] <= d1)]
    if team_filter != "(todos)":
        fx = fx[(fx["home_team"] == team_filter) | (fx["away_team"] == team_filter)]

    st.caption(f"**{len(fx)}** fixtures seleccionados.")

    if fx.empty:
        st.info("Ningún fixture coincide con los filtros.")
        return

    if not st.button("Predecir todos", type="primary"):
        st.info("Pulsa **Predecir todos** para correr el Ensemble sobre los fixtures "
                "filtrados. La caché de Streamlit reutiliza resultados entre toggles.")
        st.dataframe(
            fx[["match_date", "home_team", "away_team", "venue_id"]].assign(
                match_date=fx["match_date"].dt.date),
            hide_index=True, width='stretch',
        )
        return

    coefs_default = AdjustCoefs()
    coefs_payload = (
        coefs_default.squad_value, coefs_default.pct_top5, coefs_default.avg_caps,
        coefs_default.altitude_sl_baseline_m, coefs_default.altitude_per_1000m,
        coefs_default.travel_per_1000km, coefs_default.rest_days, coefs_default.log_cap,
    )

    cmp_ctx = ctx.to_comparison_context()
    table = _predict_fixtures(cmp_ctx, fx, adjust, calibrate, coefs_payload)

    tags = []
    if adjust:
        tags.append("**con ajuste WC2026**")
    if calibrate:
        tags.append("**calibrado**")
    tag_str = " · ".join(tags) if tags else "raw"
    st.markdown(f"#### Predicciones — modelo Ensemble (α=0.5) · {tag_str}")
    st.dataframe(_style_probs(table), hide_index=True, width='stretch')

    st.download_button(
        "⬇️ Descargar CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=("wc2026_predictions_adjusted.csv" if adjust
                   else "wc2026_predictions_raw.csv"),
        mime="text/csv",
    )

    # ===== Sedes =====
    st.markdown("---")
    st.markdown("#### 🏟️ Sedes (16)")
    venues = ctx.wc_venues.copy()
    st.map(venues.rename(columns={"lat": "latitude", "lon": "longitude"}),
           size=20, color="#1f77b4")
    st.dataframe(
        venues.assign(altitude_m=venues["altitude_m"].astype(int))
              .sort_values("altitude_m", ascending=False),
        hide_index=True, width='stretch',
    )

    # ===== Squads =====
    st.markdown("---")
    st.markdown("#### 👥 Snapshot de squad (junio 2026)")
    sq = ctx.wc_squads.sort_values("squad_market_value_eur_m", ascending=False)
    st.dataframe(
        sq.style.format({
            "squad_market_value_eur_m": "{:,.0f}",
            "pct_top5_league": "{:.0f}",
            "avg_age": "{:.1f}",
            "avg_caps": "{:.0f}",
            "fifa_overall_avg": "{:.1f}",
        }).background_gradient(subset=["squad_market_value_eur_m"], cmap="Greens"),
        hide_index=True, width='stretch',
    )
