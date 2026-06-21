"""Inferencia: dado un set de fixtures pendientes, produce predicciones.

Train/serve parity: las features se construyen con el MISMO código que en entrenamiento
(`features.builder.build_features`) sobre la unión [historial completo, fixtures con goles
NaN]. Eso garantiza que los features generados son point-in-time correctos.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

import pandas as pd

from ..features.builder import build_features
from ..features.wc2026_context import resolve_from_fixtures_table
from ..ingest.fixtures import load_pending_fixtures
from ..ingest.results import load_results
from ..logging_utils import get_logger
from ..models.dixon_coles import (
    FitConfig,
    derived_markets,
    fit,
    result_probs,
    score_matrix,
    top_scorelines,
)
from .calibrator_loader import load_calibrators
from .wc2026_adjust import AdjustCoefs, adjust_lambdas

log = get_logger(__name__)


@dataclass
class MatchPrediction:
    match_date: date
    competition: str
    stage: str
    home_team: str
    away_team: str
    p_home_win: float
    p_draw: float
    p_away_win: float
    lam_home: float
    mu_away: float
    expected_goals_total: float
    btts: float
    over_1_5: float
    over_2_5: float
    over_3_5: float
    top1_scoreline: str
    top1_prob: float
    top5: list[tuple[int, int, float]]


def _hosts_for_world_cup_2026() -> dict[str, set[str]]:
    """USA, Canadá y México son anfitriones del Mundial 2026."""
    return {
        "FIFA World Cup": {"United States", "Canada", "Mexico"},
    }


def predict_fixtures(
    fixtures: pd.DataFrame,
    *,
    config: FitConfig | None = None,
    asof: pd.Timestamp | None = None,
    wc2026_adjust: bool = False,
    wc2026_coefs: AdjustCoefs | None = None,
    calibrate: bool = True,
) -> list[MatchPrediction]:
    """Entrena DC con todo lo disponible hasta `asof` y predice cada fixture.

    Si `wc2026_adjust=True`, aplica la capa post-hoc a los λ/μ de los fixtures
    cuyo (home, away, match_date) aparezca en `wc2026_fixtures_context.csv`.
    Fixtures fuera del Mundial quedan sin ajuste.
    """
    cfg = config or FitConfig(verbose=False)
    results = load_results()
    if asof is None:
        asof = pd.Timestamp(fixtures["match_date"].min()) if len(fixtures) else pd.Timestamp.today()

    # Unión para feature builder: histórico + fixtures con goles NaN
    fx = fixtures.copy()
    fx["match_id"] = [
        f"FX_{i}_{r['home_team'][:3]}_{r['away_team'][:3]}"
        for i, r in fx.iterrows()
    ]
    fx["home_goals"] = pd.NA
    fx["away_goals"] = pd.NA
    fx["venue_country"] = ""
    if "stage" not in fx.columns:
        fx["stage"] = "other"

    combined = pd.concat([
        results.assign(stage=results.get("stage", "other")),
        fx[results.columns.intersection(fx.columns).tolist()
           + [c for c in fx.columns if c not in results.columns]],
    ], ignore_index=True)

    feats = build_features(combined, host_overrides=_hosts_for_world_cup_2026())
    train = feats[~feats["match_id"].isin(fx["match_id"])].dropna(
        subset=["home_goals", "away_goals"])
    test = feats[feats["match_id"].isin(fx["match_id"])]

    log.info("predict_fixtures: train=%d fixtures=%d asof=%s",
             len(train), len(test), asof.date())
    params = fit(train, asof=asof, config=cfg)

    # `predict_fixtures` usa DC standalone para serve simple; aplica el calibrador dc.
    dc_calibrator = load_calibrators().get("dc") if calibrate else None

    out: list[MatchPrediction] = []
    for r in test.itertuples(index=False):
        lam, mu = params.lambda_mu([r.home_team], [r.away_team], [bool(r.neutral_venue)])
        lam_h, mu_a = float(lam[0]), float(mu[0])
        if wc2026_adjust:
            fctx = resolve_from_fixtures_table(r.home_team, r.away_team,
                                                pd.Timestamp(r.match_date))
            adj = adjust_lambdas(lam_h, mu_a, r.home_team, r.away_team,
                                  fctx, wc2026_coefs)
            if adj.applied:
                log.info("wc2026 adjust %s vs %s: Δlogλ=(%.3f, %.3f) components=%s",
                         r.home_team, r.away_team,
                         adj.log_delta_home, adj.log_delta_away, adj.components)
            lam_h, mu_a = adj.lam_home, adj.lam_away
        mat = score_matrix(lam_h, mu_a, params.rho)
        probs = result_probs(mat)
        derived = derived_markets(mat)
        top = top_scorelines(mat, 5)

        p_h, p_d, p_a = probs["home_win"], probs["draw"], probs["away_win"]
        if dc_calibrator is not None:
            import numpy as _np
            sm = dc_calibrator.transform(_np.array([[p_h, p_d, p_a]]))[0]
            p_h, p_d, p_a = float(sm[0]), float(sm[1]), float(sm[2])

        out.append(MatchPrediction(
            match_date=r.match_date,
            competition=r.competition,
            stage=r.stage,
            home_team=r.home_team,
            away_team=r.away_team,
            p_home_win=p_h,
            p_draw=p_d,
            p_away_win=p_a,
            lam_home=lam_h,
            mu_away=mu_a,
            expected_goals_total=lam_h + mu_a,
            btts=derived["btts"],
            over_1_5=derived["over_1_5"],
            over_2_5=derived["over_2_5"],
            over_3_5=derived["over_3_5"],
            top1_scoreline=f"{top[0][0]}-{top[0][1]}",
            top1_prob=top[0][2],
            top5=top,
        ))
    return out


def predictions_to_dataframe(preds: list[MatchPrediction]) -> pd.DataFrame:
    return pd.DataFrame([{**asdict(p), "top5": str(p.top5)} for p in preds])


def predict_pending_world_cup(
    *, wc2026_adjust: bool = False, calibrate: bool = True,
) -> pd.DataFrame:
    """Camino feliz: usa `data/raw/fixtures_pending.csv` y produce predicciones."""
    fx = load_pending_fixtures()
    if fx.empty:
        log.warning("no pending fixtures")
        return pd.DataFrame()
    preds = predict_fixtures(fx, wc2026_adjust=wc2026_adjust, calibrate=calibrate)
    return predictions_to_dataframe(preds)
