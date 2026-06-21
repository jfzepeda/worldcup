"""Pestaña Simulador: predice un partido con los 4 modelos."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from worldcup_ml.serve.compare import compare_match, comparison_summary
from worldcup_ml.serve.wc2026_adjust import AdjustCoefs, adjust_lambdas
from worldcup_ml.features.wc2026_context import (
    resolve_context,
    resolve_from_fixtures_table,
)

from _data import AppContext
from _helpers import safe_for_bayes
from _plots import (
    plot_bayes_ci,
    plot_score_matrix,
    plot_top_scorelines,
    plot_wc2026_components,
)


def _abbr(name: str) -> str:
    parts = name.replace("&", "").split()
    if len(parts) == 1:
        return parts[0][:3].upper()
    return "".join(p[0] for p in parts[:3]).upper()


def _lookup_fixture(ctx: AppContext, home: str, away: str) -> pd.Series | None:
    """Busca un fixture WC2026 que coincida con (home, away). None si no existe."""
    fx = ctx.wc_fixtures
    if fx.empty:
        return None
    hit = fx[(fx["home_team"] == home) & (fx["away_team"] == away)]
    if hit.empty:
        # Probar swap (si el usuario los puso al revés).
        hit = fx[(fx["home_team"] == away) & (fx["away_team"] == home)]
        if hit.empty:
            return None
    return hit.iloc[0]


def _wc2026_panel(ctx: AppContext, home: str, away: str
                  ) -> tuple[bool, pd.Timestamp | None, str | None, AdjustCoefs]:
    """Panel UI del ajuste WC2026. Retorna (enabled, match_date, venue_id, coefs).

    Si el par está en la tabla de fixtures, autocompleta fecha + sede.
    """
    auto = _lookup_fixture(ctx, home, away)
    auto_match = auto is not None
    default_on = bool(auto_match)

    with st.expander("🇲🇽 Ajuste WC2026 (squad · altitud · viaje · descanso)",
                     expanded=default_on):
        enabled = st.checkbox(
            "Aplicar ajuste post-hoc",
            value=default_on,
            help=("Multiplica λ por exp(Σ wᵢ·zᵢ) usando diferenciales de squad, "
                  "altitud de la sede, viaje (haversine) y descanso relativo. "
                  "Calibrado con Poisson GLM sobre n=256 partidos del Mundial."),
        )

        venues = ctx.wc_venues
        venue_options = ["(ninguna)"] + venues["venue_id"].tolist()
        venue_labels = {
            v["venue_id"]: f"{v['venue_id']} · {v['stadium']} · {v['city']} "
                           f"({int(v['altitude_m'])} m)"
            for _, v in venues.iterrows()
        }
        venue_labels["(ninguna)"] = "(ninguna)"

        if auto_match:
            default_venue = auto["venue_id"]
            default_date = pd.Timestamp(auto["match_date"]).date()
            st.caption(
                f"✅ Fixture detectado en `wc2026_fixtures_context.csv`: "
                f"**{auto['home_team']} vs {auto['away_team']}** "
                f"@ **{venue_labels.get(auto['venue_id'], auto['venue_id'])}** "
                f"el **{default_date}**"
            )
        else:
            default_venue = "(ninguna)"
            default_date = pd.Timestamp("2026-06-11").date()
            if enabled:
                st.caption("ℹ️ No es un fixture conocido — elige sede/fecha manualmente "
                           "para resolver el contexto físico.")

        c1, c2 = st.columns([1, 1])
        with c1:
            venue_id = st.selectbox(
                "Sede",
                venue_options,
                index=venue_options.index(default_venue),
                format_func=lambda k: venue_labels.get(k, k),
                disabled=not enabled,
            )
        with c2:
            match_date = st.date_input(
                "Fecha del partido", value=default_date, disabled=not enabled,
            )

        with st.expander("Coeficientes (avanzado)", expanded=False):
            cc1, cc2 = st.columns(2)
            with cc1:
                w_sq = st.slider("w · squad_value (por z)", 0.0, 0.20, 0.05, 0.005)
                w_top5 = st.slider("w · pct_top5 (por z)", 0.0, 0.15, 0.03, 0.005)
                w_caps = st.slider("w · avg_caps (por z)", 0.0, 0.10, 0.02, 0.005)
            with cc2:
                w_alt = st.slider("w · altitud (por 1000 m)",
                                   -0.30, 0.00, -0.098, 0.002)
                w_trv = st.slider("w · viaje (por 1000 km)",
                                   -0.20, 0.00, -0.05, 0.005)
                w_rest = st.slider("w · descanso (por día)",
                                    -0.02, 0.02, 0.0051, 0.0005, format="%.4f")
            log_cap = st.slider("log_cap (±)", 0.05, 1.00, 0.40, 0.05)

        coefs = AdjustCoefs(
            squad_value=w_sq, pct_top5=w_top5, avg_caps=w_caps,
            altitude_per_1000m=w_alt, travel_per_1000km=w_trv,
            rest_days=w_rest, log_cap=log_cap,
        )

    venue_arg = None if venue_id == "(ninguna)" else venue_id
    date_arg = pd.Timestamp(match_date) if enabled else None
    return enabled, date_arg, venue_arg, coefs


def _render_wc2026_breakdown(ctx: AppContext, home: str, away: str,
                              match_date: pd.Timestamp | None,
                              venue_id: str | None,
                              coefs: AdjustCoefs) -> None:
    """Aplica adjust_lambdas con λ=1, λ=1 → expone solo los multiplicadores netos."""
    fixture_ctx = None
    if match_date is not None:
        fixture_ctx = resolve_from_fixtures_table(home, away, match_date)
    if fixture_ctx is None and venue_id is not None:
        fixture_ctx = resolve_context(
            match_date=match_date or pd.Timestamp.today(),
            venue_id=venue_id,
        )

    result = adjust_lambdas(1.0, 1.0, home, away, fixture_ctx, coefs)

    if not result.applied:
        st.warning("⚠️ El ajuste WC2026 está activo pero no se aplicó ningún "
                   "componente: ni el squad de ambos equipos ni el venue resolvieron. "
                   "Las predicciones de arriba son sin ajuste.")
        return

    mh = math.exp(result.log_delta_home)
    ma = math.exp(result.log_delta_away)
    k1, k2, k3 = st.columns(3)
    k1.metric(f"× λ({_abbr(home)})", f"{mh:.3f}",
              delta=f"{(mh - 1) * 100:+.1f} %")
    k2.metric(f"× μ({_abbr(away)})", f"{ma:.3f}",
              delta=f"{(ma - 1) * 100:+.1f} %")
    k3.metric("Componentes aplicados", len(result.components))

    cleft, cright = st.columns([3, 2])
    with cleft:
        st.plotly_chart(
            plot_wc2026_components(result.components,
                                    result.log_delta_home, result.log_delta_away,
                                    home, away),
            width='stretch',
        )
    with cright:
        if fixture_ctx is not None:
            st.markdown("**Contexto físico**")
            st.write({
                "altitud (m)": fixture_ctx.altitude_m,
                "viaje home (km)": round(fixture_ctx.travel_km_home, 1),
                "viaje away (km)": round(fixture_ctx.travel_km_away, 1),
                "rest_home (d)": fixture_ctx.rest_days_home,
                "rest_away (d)": fixture_ctx.rest_days_away,
            })
        squad = ctx.wc_squads.set_index("team")
        cards = []
        for t in (home, away):
            if t in squad.index:
                r = squad.loc[t]
                cards.append({
                    "team": t,
                    "market_value_M€": float(r["squad_market_value_eur_m"]),
                    "pct_top5": float(r["pct_top5_league"]),
                    "avg_caps": float(r["avg_caps"]),
                    "fifa_overall": float(r["fifa_overall_avg"]),
                })
        if cards:
            st.markdown("**Snapshot de squad**")
            st.dataframe(pd.DataFrame(cards), hide_index=True, width='stretch')


def render_matchup(ctx: AppContext) -> None:
    st.subheader("Simulador de enfrentamientos")
    st.caption("Compara los 4 modelos (Dixon-Coles, ML→λ LightGBM, Bayes MCMC, Ensemble) "
               "sobre un mismo partido sintético.")

    c1, c2 = st.columns(2)
    with c1:
        home = st.selectbox("Equipo local", ctx.teams, index=ctx.teams.index("Mexico")
                            if "Mexico" in ctx.teams else 0)
    with c2:
        default_away = "South Korea" if "South Korea" in ctx.teams else ctx.teams[1]
        away = st.selectbox("Equipo visitante", ctx.teams,
                            index=ctx.teams.index(default_away))

    if home == away:
        st.warning("Elige dos equipos distintos.")
        return

    o1, o2, o3, o4, o5 = st.columns(5)
    neutral = o1.checkbox("Cancha neutral", value=False)
    is_host_home = o2.checkbox(f"{home} es anfitrión", value=False)
    is_host_away = o3.checkbox(f"{away} es anfitrión", value=False)
    alpha = o4.slider("α ensemble (peso DC)", 0.0, 1.0, 0.5, 0.05)
    calibrate = o5.checkbox(
        "Calibrar probas", value=True,
        help="Aplica isotonic calibrator (data/models/calibration.json) a las probas W/D/L.",
    )

    wc_enabled, wc_date, wc_venue, wc_coefs = _wc2026_panel(ctx, home, away)

    for team in (home, away):
        if not safe_for_bayes(team, ctx):
            st.warning(f"⚠️ Bayes no conoce a **{team}** "
                       f"({len(ctx.bayes.teams)} equipos en su universo) — se omitirá ese modelo.")

    if not st.button("Predecir", type="primary"):
        st.info("Pulsa **Predecir** para correr los modelos.")
        return

    with st.spinner("Calculando…"):
        preds = compare_match(
            ctx.to_comparison_context(),
            home=home, away=away,
            neutral=neutral,
            is_host_home=is_host_home, is_host_away=is_host_away,
            ensemble_alpha=alpha,
            wc2026_adjust=wc_enabled,
            wc2026_match_date=wc_date,
            wc2026_venue_id=wc_venue,
            wc2026_coefs=wc_coefs if wc_enabled else None,
            calibrate=calibrate,
        )

    if wc_enabled:
        st.markdown("#### Desglose del ajuste WC2026")
        _render_wc2026_breakdown(ctx, home, away, wc_date, wc_venue, wc_coefs)
        st.markdown("---")

    cols = st.columns(len(preds))
    for col, p in zip(cols, preds):
        with col:
            st.markdown(f"**{p.name}**")
            st.metric(f"P({_abbr(home)})", f"{p.p_home_win:.1%}")
            st.metric("P(empate)", f"{p.p_draw:.1%}")
            st.metric(f"P({_abbr(away)})", f"{p.p_away_win:.1%}")
            st.caption(f"E[goles] = {p.expected_goals:.2f} · O2.5 = {p.over_2_5:.1%}")

    st.markdown("---")
    st.markdown("#### Matriz de probabilidad por marcador")
    model_tabs = st.tabs([p.name for p in preds])
    for tab, p in zip(model_tabs, preds):
        with tab:
            left, right = st.columns([1, 1])
            with left:
                st.plotly_chart(plot_score_matrix(p.matrix, home, away, title=p.name),
                                width='stretch')
            with right:
                st.plotly_chart(plot_top_scorelines(p.top_scorelines[:10], home, away,
                                                    title=f"Top-10 — {p.name}"),
                                width='stretch')

    bayes = next((p for p in preds if p.lam_home_ci is not None), None)
    if bayes is not None:
        st.markdown("#### Bayes — incertidumbre sobre λ y μ")
        st.plotly_chart(
            plot_bayes_ci(bayes.lam_home_ci, bayes.lam_home,
                          bayes.mu_away_ci, bayes.mu_away, home, away),
            width='stretch',
        )

    st.markdown("#### Resumen comparativo")
    st.dataframe(
        comparison_summary(preds, _abbr(home), _abbr(away)),
        hide_index=True, width='stretch',
    )
