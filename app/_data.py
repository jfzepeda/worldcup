"""Loaders cacheados que comparten contexto entre las dos pestañas."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from worldcup_ml.features.builder import build_features
from worldcup_ml.features.elo import compute_elo_snapshots, latest_ratings
from worldcup_ml.features.wc2026_context import (
    load_fixtures as _load_wc_fixtures_raw,
    load_squads as _load_wc_squads_raw,
    load_venues as _load_wc_venues_raw,
)
from worldcup_ml.ingest.results import load_results
from worldcup_ml.models.bayes import BayesConfig, BayesPosterior, bayes_or_load
from worldcup_ml.models.dixon_coles import DCParams, FitConfig, fit
from worldcup_ml.models.ml_lambda import LambdaModel, fit_lambda_model
from worldcup_ml.paths import data_dir
from worldcup_ml.serve.compare import ComparisonContext


@dataclass
class AppContext:
    results: pd.DataFrame
    features: pd.DataFrame
    elo_snapshots: pd.DataFrame
    latest_elo: pd.DataFrame
    dc: DCParams
    ml: LambdaModel
    bayes: BayesPosterior
    asof: pd.Timestamp
    teams: list[str]
    wc_venues: pd.DataFrame
    wc_squads: pd.DataFrame
    wc_fixtures: pd.DataFrame

    def to_comparison_context(self) -> ComparisonContext:
        return ComparisonContext(
            dc_params=self.dc, ml_model=self.ml, bayes_post=self.bayes,
            features=self.features, asof=self.asof,
        )

    def wc_teams(self) -> list[str]:
        """Equipos clasificados al Mundial 2026 (unión de home/away en fixtures)."""
        if self.wc_fixtures.empty:
            return []
        ts = set(self.wc_fixtures["home_team"]).union(self.wc_fixtures["away_team"])
        return sorted(ts)


@st.cache_resource(show_spinner="Cargando resultados…")
def _load_results() -> pd.DataFrame:
    return load_results()


@st.cache_resource(show_spinner="Construyendo feature store…")
def _load_features(_results: pd.DataFrame) -> pd.DataFrame:
    return build_features(_results)


@st.cache_resource(show_spinner="Calculando snapshots ELO…")
def _load_elo_snapshots(_results: pd.DataFrame) -> pd.DataFrame:
    snaps = compute_elo_snapshots(_results)
    return snaps.merge(
        _results[["match_id", "match_date", "home_team", "away_team"]],
        on="match_id", how="left",
    )


@st.cache_resource(show_spinner="Calculando ELO actual…")
def _load_latest_elo(_results: pd.DataFrame) -> pd.DataFrame:
    return latest_ratings(_results)


@st.cache_resource(show_spinner="Cargando Dixon-Coles…")
def _load_dc(_features: pd.DataFrame, asof: pd.Timestamp) -> DCParams:
    cache = data_dir() / "models" / "dc.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    feats_pit = _features[pd.to_datetime(_features["match_date"]) < asof].dropna(
        subset=["home_goals", "away_goals"])
    params = fit(feats_pit, asof=asof, config=FitConfig(verbose=False))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(params, fh)
    return params


@st.cache_resource(show_spinner="Entrenando LightGBM…")
def _load_ml(_features: pd.DataFrame, asof: pd.Timestamp) -> LambdaModel:
    feats_pit = _features[pd.to_datetime(_features["match_date"]) < asof].dropna(
        subset=["home_goals", "away_goals"])
    return fit_lambda_model(feats_pit, val_fraction=0.1, num_boost_round=2000)


@st.cache_resource(show_spinner="Cargando/ajustando Bayes MCMC (primer arranque ~45s)…")
def _load_bayes(_features: pd.DataFrame, asof: pd.Timestamp) -> BayesPosterior:
    feats_pit = _features[pd.to_datetime(_features["match_date"]) < asof].dropna(
        subset=["home_goals", "away_goals"])
    cache = data_dir() / "models" / "bayes.pkl"
    return bayes_or_load(cache, feats_pit, asof=asof,
                         config=BayesConfig(draws=600, tune=600, chains=2))


@st.cache_resource(show_spinner="Cargando referencias WC2026…")
def _load_wc_reference() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return _load_wc_venues_raw(), _load_wc_squads_raw(), _load_wc_fixtures_raw()


@st.cache_resource(show_spinner="Preparando contexto…")
def load_app_context() -> AppContext:
    results = _load_results()
    features = _load_features(results)
    asof = pd.Timestamp(pd.to_datetime(features["match_date"]).max())
    elo_snaps = _load_elo_snapshots(results)
    latest_elo = _load_latest_elo(results)
    dc = _load_dc(features, asof)
    ml = _load_ml(features, asof)
    bayes = _load_bayes(features, asof)
    wc_venues, wc_squads, wc_fixtures = _load_wc_reference()

    teams = sorted(set(dc.teams) & set(latest_elo["team"]))
    return AppContext(
        results=results, features=features,
        elo_snapshots=elo_snaps, latest_elo=latest_elo,
        dc=dc, ml=ml, bayes=bayes, asof=asof, teams=teams,
        wc_venues=wc_venues, wc_squads=wc_squads, wc_fixtures=wc_fixtures,
    )
