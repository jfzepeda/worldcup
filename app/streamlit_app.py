"""Entrypoint de la UI. Lanzar con `make ui` o `uv run streamlit run app/streamlit_app.py`."""

from __future__ import annotations

import sys
from pathlib import Path

# Permite ejecutar `streamlit run app/streamlit_app.py` desde la raíz del repo
# sin necesidad de instalar el paquete en modo editable.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st  # noqa: E402

from _country import render_country  # noqa: E402
from _data import load_app_context  # noqa: E402
from _matchup import render_matchup  # noqa: E402
from _simulate import render_simulate  # noqa: E402
from _wc2026 import render_wc2026  # noqa: E402

st.set_page_config(page_title="worldcup-ml", page_icon="⚽", layout="wide")

st.title("⚽ worldcup-ml")
st.caption("Predicciones del Mundial 2026: Dixon-Coles · ML→λ · Bayes · Ensemble")

ctx = load_app_context()

with st.sidebar:
    st.markdown("### Contexto")
    st.write(f"`asof = {ctx.asof.date()}`")
    st.write(f"Equipos disponibles: **{len(ctx.teams)}**")
    st.write(f"Bayes universo: **{len(ctx.bayes.teams)}**")
    st.write(f"Partidos en dataset: **{len(ctx.results):,}**")
    st.markdown("---")
    st.markdown("### Mundial 2026")
    st.write(f"Fixtures cargados: **{len(ctx.wc_fixtures)}**")
    st.write(f"Sedes: **{len(ctx.wc_venues)}**")
    st.write(f"Squad snapshot: **{len(ctx.wc_squads)}** equipos")
    from worldcup_ml.serve.calibrator_loader import load_calibrators
    cals = load_calibrators()
    st.write(f"Calibradores: **{', '.join(sorted(cals)) if cals else 'ninguno'}**")
    if st.button("🔄 Refit Bayes (limpia cache)"):
        from worldcup_ml.paths import data_dir
        pkl = data_dir() / "models" / "bayes.pkl"
        if pkl.exists():
            pkl.unlink()
        st.cache_resource.clear()
        st.rerun()

tab_stats, tab_sim, tab_wc, tab_mc = st.tabs(
    ["📊 Stats por país", "🎯 Simulador", "🏆 Mundial 2026", "🎲 Simulación"]
)
with tab_stats:
    render_country(ctx)
with tab_sim:
    render_matchup(ctx)
with tab_wc:
    render_wc2026(ctx)
with tab_mc:
    render_simulate(ctx)
