"""Comparador: predice un partido con los 3 modelos (DC, ML→λ, Bayes) y un ensemble.

Todos los modelos comparten la corrección Dixon-Coles τ al construir la matriz final,
de modo que las diferencias reflejan únicamente cómo estima cada uno los λ/μ.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features.builder import build_features
from ..features.wc2026_context import (
    FixtureContext,
    resolve_context,
    resolve_from_fixtures_table,
)
from ..ingest.results import load_results
from ..logging_utils import get_logger
from ..models.bayes import BayesConfig, BayesPosterior, fit_bayes, predict_match_bayes
from ..models.dixon_coles import (
    DCParams,
    FitConfig,
    derived_markets,
    fit,
    result_probs,
    score_matrix,
    top_scorelines,
)
from ..models.ensemble import blend_lambdas
from ..models.ml_lambda import LambdaModel, fit_lambda_model, predict_match_lambdas
from ..paths import features_dir
from .calibrator_loader import load_calibrators
from .wc2026_adjust import AdjustCoefs, adjust_lambdas

log = get_logger(__name__)


@dataclass
class ModelPrediction:
    name: str
    lam_home: float
    mu_away: float
    lam_home_ci: tuple[float, float] | None  # solo Bayes
    mu_away_ci: tuple[float, float] | None
    matrix: np.ndarray
    p_home_win: float
    p_draw: float
    p_away_win: float
    expected_goals: float
    over_2_5: float
    btts: float
    top_scorelines: list[tuple[int, int, float]]


def _summarize(name: str, mat: np.ndarray, lam: float, mu: float,
               lam_ci: tuple[float, float] | None = None,
               mu_ci: tuple[float, float] | None = None,
               top_k: int = 10) -> ModelPrediction:
    r = result_probs(mat)
    d = derived_markets(mat)
    return ModelPrediction(
        name=name,
        lam_home=lam, mu_away=mu,
        lam_home_ci=lam_ci, mu_away_ci=mu_ci,
        matrix=mat,
        p_home_win=r["home_win"], p_draw=r["draw"], p_away_win=r["away_win"],
        expected_goals=lam + mu,
        over_2_5=d["over_2_5"], btts=d["btts"],
        top_scorelines=top_scorelines(mat, top_k),
    )


@dataclass
class ComparisonContext:
    dc_params: DCParams
    ml_model: LambdaModel
    bayes_post: BayesPosterior
    features: pd.DataFrame   # feature store completo (para extraer row del fixture)
    asof: pd.Timestamp


def build_comparison_context(
    *,
    asof: pd.Timestamp | None = None,
    dc_cfg: FitConfig | None = None,
    bayes_cfg: BayesConfig | None = None,
    use_cached_dc: bool = True,
) -> ComparisonContext:
    """Entrena (o carga) los 3 modelos sobre el mismo feature store point-in-time."""
    results = load_results()
    feats = build_features(results)
    if asof is None:
        asof = pd.Timestamp(pd.to_datetime(feats["match_date"]).max())

    feats_pit = feats[pd.to_datetime(feats["match_date"]) < asof].dropna(
        subset=["home_goals", "away_goals"])

    dc_cfg = dc_cfg or FitConfig(verbose=False)
    cache = features_dir().parent / "models" / "dc.pkl"
    if use_cached_dc and cache.exists():
        log.info("loading cached DC params from %s", cache)
        with open(cache, "rb") as fh:
            dc_params = pickle.load(fh)
    else:
        dc_params = fit(feats_pit, asof=asof, config=dc_cfg)

    log.info("training ml_lambda...")
    ml_model = fit_lambda_model(feats_pit, val_fraction=0.1, num_boost_round=2000)

    log.info("fitting bayes...")
    bayes_cfg = bayes_cfg or BayesConfig(draws=600, tune=600, chains=2)
    bayes_post = fit_bayes(feats_pit, asof=asof, config=bayes_cfg)

    return ComparisonContext(
        dc_params=dc_params, ml_model=ml_model, bayes_post=bayes_post,
        features=feats, asof=asof,
    )


def _build_fixture_row(
    features: pd.DataFrame,
    home: str,
    away: str,
    competition: str,
    stage: str,
    neutral: bool,
    is_host_home: bool,
    is_host_away: bool,
    asof: pd.Timestamp,
) -> pd.Series:
    """Construye una fila de fixture sintética para alimentar ML→λ.

    Toma los ELO y rolling más recientes disponibles para cada equipo desde el
    feature store ya computado.
    """
    feats = features.copy()
    feats["match_date"] = pd.to_datetime(feats["match_date"])

    def _latest_for(team: str) -> dict:
        as_home = feats[(feats["home_team"] == team) & (feats["match_date"] < asof)]
        as_away = feats[(feats["away_team"] == team) & (feats["match_date"] < asof)]
        last_home = as_home.sort_values("match_date").tail(1)
        last_away = as_away.sort_values("match_date").tail(1)
        if not last_home.empty and (last_away.empty or
                                    last_home["match_date"].iloc[0] >= last_away["match_date"].iloc[0]):
            return {
                "elo": float(last_home["elo_home"].iloc[0]),
                "gf_roll": float(last_home["gf_home_roll"].iloc[0]),
                "ga_roll": float(last_home["ga_home_roll"].iloc[0]),
                "ppg_roll": float(last_home["ppg_home_roll"].iloc[0]),
                "matches_seen": int(last_home["matches_home_seen"].iloc[0]),
                "rest_days": 7,
                "congestion": 0,
            }
        if not last_away.empty:
            return {
                "elo": float(last_away["elo_away"].iloc[0]),
                "gf_roll": float(last_away["gf_away_roll"].iloc[0]),
                "ga_roll": float(last_away["ga_away_roll"].iloc[0]),
                "ppg_roll": float(last_away["ppg_away_roll"].iloc[0]),
                "matches_seen": int(last_away["matches_away_seen"].iloc[0]),
                "rest_days": 7,
                "congestion": 0,
            }
        return {"elo": 1500.0, "gf_roll": 1.2, "ga_roll": 1.2, "ppg_roll": 1.0,
                "matches_seen": 0, "rest_days": 30, "congestion": 0}

    sh = _latest_for(home)
    sa = _latest_for(away)
    return pd.Series({
        "match_id": "compare_synthetic",
        "match_date": asof.date(),
        "competition": competition,
        "stage": stage,
        "home_team": home,
        "away_team": away,
        "neutral_venue": neutral,
        "is_host_home": is_host_home,
        "is_host_away": is_host_away,
        "elo_home": sh["elo"], "elo_away": sa["elo"],
        "elo_diff": sh["elo"] - sa["elo"],
        "gf_home_roll": sh["gf_roll"], "ga_home_roll": sh["ga_roll"],
        "gf_away_roll": sa["gf_roll"], "ga_away_roll": sa["ga_roll"],
        "ppg_home_roll": sh["ppg_roll"], "ppg_away_roll": sa["ppg_roll"],
        "matches_home_seen": sh["matches_seen"],
        "matches_away_seen": sa["matches_seen"],
        "rest_days_home": sh["rest_days"], "rest_days_away": sa["rest_days"],
        "congestion_home": sh["congestion"], "congestion_away": sa["congestion"],
        "h2h_home_winrate": 0.5, "h2h_n": 0,
        "home_goals": None, "away_goals": None,
    })


def _resolve_wc2026_ctx(
    home: str,
    away: str,
    match_date: pd.Timestamp | None,
    venue_id: str | None,
) -> FixtureContext | None:
    """Intenta resolver el contexto del fixture WC2026 — primero por tabla,
    luego por venue_id si fue provisto. None si no se puede.
    """
    if match_date is not None:
        ctx = resolve_from_fixtures_table(home, away, match_date)
        if ctx is not None:
            return ctx
    if venue_id is not None:
        return resolve_context(
            match_date=match_date or pd.Timestamp.today(),
            venue_id=venue_id,
        )
    return None


def _apply_calibration(
    pred: ModelPrediction, cal_key: str, calibrators: dict
) -> ModelPrediction:
    """Aplica τ in-place sobre las probs W/D/L. Identity si el modelo no está en el dict."""
    if not calibrators or cal_key not in calibrators:
        return pred
    cal = calibrators[cal_key]
    raw = np.array([[pred.p_home_win, pred.p_draw, pred.p_away_win]])
    smoothed = cal.transform(raw)[0]
    pred.p_home_win = float(smoothed[0])
    pred.p_draw = float(smoothed[1])
    pred.p_away_win = float(smoothed[2])
    return pred


def compare_match(
    ctx: ComparisonContext,
    *,
    home: str,
    away: str,
    competition: str = "FIFA World Cup",
    stage: str = "group",
    neutral: bool = False,
    is_host_home: bool = False,
    is_host_away: bool = False,
    ensemble_alpha: float = 0.5,
    wc2026_adjust: bool = False,
    wc2026_match_date: pd.Timestamp | None = None,
    wc2026_venue_id: str | None = None,
    wc2026_coefs: AdjustCoefs | None = None,
    calibrate: bool = True,
) -> list[ModelPrediction]:
    """Predice un partido con DC, ML→λ, Bayes y un ensemble; devuelve lista ordenada.

    Si `wc2026_adjust=True`, intenta resolver contexto de fixture (squad + venue +
    viaje + descanso) y aplica un multiplicador en log-λ antes de la matriz.
    Si no se puede resolver ningún componente, los λ quedan inalterados.
    """
    rho = ctx.dc_params.rho

    fixture_ctx = (
        _resolve_wc2026_ctx(home, away, wc2026_match_date, wc2026_venue_id)
        if wc2026_adjust else None
    )

    def _maybe_adjust(lam: float, mu: float) -> tuple[float, float]:
        if not wc2026_adjust:
            return lam, mu
        r = adjust_lambdas(lam, mu, home, away, fixture_ctx, wc2026_coefs)
        if r.applied:
            log.info("wc2026 adjust %s vs %s: Δlogλ=(%.3f, %.3f) components=%s",
                     home, away, r.log_delta_home, r.log_delta_away, r.components)
        return r.lam_home, r.lam_away

    # --- DC ---
    lam_dc, mu_dc = ctx.dc_params.lambda_mu([home], [away], [neutral])
    lam_dc, mu_dc = float(lam_dc[0]), float(mu_dc[0])
    lam_dc, mu_dc = _maybe_adjust(lam_dc, mu_dc)
    mat_dc = score_matrix(lam_dc, mu_dc, rho)
    dc_pred = _summarize("Dixon-Coles", mat_dc, lam_dc, mu_dc)

    # --- ML→λ ---
    fx_row = _build_fixture_row(ctx.features, home, away, competition, stage,
                                 neutral, is_host_home, is_host_away, ctx.asof)
    lam_ml, mu_ml = predict_match_lambdas(ctx.ml_model, fx_row)
    lam_ml, mu_ml = _maybe_adjust(lam_ml, mu_ml)
    mat_ml = score_matrix(lam_ml, mu_ml, rho)
    ml_pred = _summarize("ML→λ (LightGBM)", mat_ml, lam_ml, mu_ml)

    # --- Bayes ---
    try:
        bres = predict_match_bayes(ctx.bayes_post, home, away,
                                    neutral=neutral, rho=rho)
        lam_b, mu_b = _maybe_adjust(bres["lam_mean"], bres["mu_mean"])
        mat_b = score_matrix(lam_b, mu_b, rho) if wc2026_adjust else bres["matrix"]
        # El ajuste es un escalar multiplicativo → escalamos también q05/q95
        # para que el CI quede coherente con el lam_mean post-ajuste.
        if wc2026_adjust and bres["lam_mean"] > 0 and bres["mu_mean"] > 0:
            kh = lam_b / bres["lam_mean"]
            ka = mu_b / bres["mu_mean"]
            lam_ci = (bres["lam_q05"] * kh, bres["lam_q95"] * kh)
            mu_ci = (bres["mu_q05"] * ka, bres["mu_q95"] * ka)
        else:
            lam_ci = (bres["lam_q05"], bres["lam_q95"])
            mu_ci = (bres["mu_q05"], bres["mu_q95"])
        bayes_pred = _summarize(
            "Bayes MCMC", mat_b, lam_b, mu_b,
            lam_ci=lam_ci, mu_ci=mu_ci,
        )
    except KeyError as e:
        log.warning("bayes skip: %s", e)
        bayes_pred = None

    # --- Ensemble: blend λ (DC + ML), corrección DC ---
    # NB: los λ_dc/λ_ml de aquí ya vienen ajustados, así que el blend opera
    # sobre los λ post-ajuste (correcto: el ajuste viaja por igual).
    lam_ens = blend_lambdas(lam_dc, lam_ml, alpha=ensemble_alpha)
    mu_ens = blend_lambdas(mu_dc, mu_ml, alpha=ensemble_alpha)
    mat_ens = score_matrix(lam_ens, mu_ens, rho)
    ens_pred = _summarize(f"Ensemble (α={ensemble_alpha:.1f} DC)", mat_ens, lam_ens, mu_ens)

    if calibrate:
        cals = load_calibrators()
        if cals:
            _apply_calibration(dc_pred, "dc", cals)
            _apply_calibration(ml_pred, "ml", cals)
            if bayes_pred is not None:
                # Bayes no tiene calibrador propio; usa el de ML (point estimates).
                _apply_calibration(bayes_pred, "ml", cals)
            _apply_calibration(ens_pred, "ens", cals)

    out = [dc_pred, ml_pred]
    if bayes_pred:
        out.append(bayes_pred)
    out.append(ens_pred)
    return out


def comparison_summary(preds: list[ModelPrediction], abbr_home: str, abbr_away: str
                       ) -> pd.DataFrame:
    rows = []
    for p in preds:
        ci = ""
        if p.lam_home_ci:
            ci = f" [{p.lam_home_ci[0]:.2f}, {p.lam_home_ci[1]:.2f}]"
        rows.append({
            "modelo": p.name,
            f"λ_{abbr_home}": f"{p.lam_home:.2f}{ci}",
            f"μ_{abbr_away}": f"{p.mu_away:.2f}",
            f"P({abbr_home})": f"{p.p_home_win:.1%}",
            "P(empate)": f"{p.p_draw:.1%}",
            f"P({abbr_away})": f"{p.p_away_win:.1%}",
            "E[goles]": f"{p.expected_goals:.2f}",
            "O2.5": f"{p.over_2_5:.1%}",
            "BTTS": f"{p.btts:.1%}",
            "top1": f"{p.top_scorelines[0][0]}-{p.top_scorelines[0][1]} ({p.top_scorelines[0][2]:.1%})",
        })
    return pd.DataFrame(rows)
