"""Pestaña Simulador: predice un partido con los 4 modelos."""

from __future__ import annotations

import streamlit as st

from worldcup_ml.serve.compare import compare_match, comparison_summary

from _data import AppContext
from _helpers import safe_for_bayes
from _plots import plot_bayes_ci, plot_score_matrix, plot_top_scorelines


def _abbr(name: str) -> str:
    parts = name.replace("&", "").split()
    if len(parts) == 1:
        return parts[0][:3].upper()
    return "".join(p[0] for p in parts[:3]).upper()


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

    o1, o2, o3, o4 = st.columns(4)
    neutral = o1.checkbox("Cancha neutral", value=False)
    is_host_home = o2.checkbox(f"{home} es anfitrión", value=False)
    is_host_away = o3.checkbox(f"{away} es anfitrión", value=False)
    alpha = o4.slider("α ensemble (peso DC)", 0.0, 1.0, 0.6, 0.05)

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
        )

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
