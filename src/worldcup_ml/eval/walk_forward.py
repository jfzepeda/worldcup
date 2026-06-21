"""Validación walk-forward multi-modelo.

Para cada fecha-corte t: entrena DC (siempre, da rho + universo) y ML→λ con todo lo
anterior a t; evalúa los partidos del bloque [t, t+horizon] con los 4 estimadores
solicitados (DC, ML→λ, Ensemble) sobre los MISMOS folds.

Reporta, por (fold × model × stage_slice):
    n, RPS, Brier, log-loss, ECE_home, ECE_away, MAE_goals, RMSE_goals.

Output: DataFrame en formato largo. Bayes (MCMC) queda fuera por costo per-fold;
se evalúa con un script aparte sobre el último fold únicamente.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from ..models.bayes import BayesConfig, fit_bayes, predict_lambdas_bayes_batch
from ..models.dixon_coles import (
    DCParams,
    FitConfig,
    fit,
    result_probs,
    score_matrix,
)
from ..models.ensemble import blend_lambda_vectors
from ..models.ml_lambda import LambdaModel, fit_lambda_model, predict_lambdas_batch
from .calibration import fit_temperature
from .metrics import (
    brier_multiclass,
    ece,
    encode_result,
    log_loss_multiclass,
    rps,
)

log = get_logger(__name__)


# Slices de stage agrupados para legibilidad.
STAGE_SLICES = {
    "all": None,
    "group": {"group"},
    "knockout": {"ko_r32", "ko_r16", "ko_qf", "ko_sf", "ko_3rd", "ko_final"},
    "qualifier": {"qualifier"},
    "friendly": {"friendly"},
    "other": {"other"},
}


@dataclass
class WFRowResult:
    fold: int
    cutoff: pd.Timestamp
    model: str
    stage_slice: str
    n_eval: int
    rps_mean: float
    brier_mean: float
    log_loss_mean: float
    mae_goals: float
    rmse_goals: float
    ece_home: float
    ece_away: float


def _dc_lambda_mu(params: DCParams, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return params.lambda_mu(
        features["home_team"].tolist(),
        features["away_team"].tolist(),
        features["neutral_venue"].astype(bool).to_numpy(),
    )


def _probs_from_lambdas(
    lam: np.ndarray, mu: np.ndarray, rho: float, max_goals: int = 8
) -> np.ndarray:
    """Construye P(W/D/L) por fila a partir de (λ, μ) con corrección DC."""
    n = len(lam)
    out = np.zeros((n, 3))
    for i in range(n):
        mat = score_matrix(float(lam[i]), float(mu[i]), rho, max_goals=max_goals)
        r = result_probs(mat)
        out[i, 0] = r["home_win"]
        out[i, 1] = r["draw"]
        out[i, 2] = r["away_win"]
    return out


def _slice_metrics(
    fold: int,
    cutoff: pd.Timestamp,
    model_name: str,
    probs: np.ndarray,
    lam: np.ndarray,
    mu: np.ndarray,
    y_h: np.ndarray,
    y_a: np.ndarray,
    stages: np.ndarray,
) -> list[WFRowResult]:
    """Computa métricas por stage_slice. Retorna lista de WFRowResult."""
    y = np.array(
        [encode_result(int(h), int(a)) for h, a in zip(y_h, y_a, strict=True)]
    )
    rows: list[WFRowResult] = []
    for slice_name, stage_set in STAGE_SLICES.items():
        mask = np.ones(len(y), dtype=bool) if stage_set is None else np.isin(stages, list(stage_set))
        if mask.sum() == 0:
            continue
        p = probs[mask]
        yi = y[mask]
        lam_i = lam[mask]
        mu_i = mu[mask]
        yh_i = y_h[mask]
        ya_i = y_a[mask]

        rps_v = float(rps(p, yi).mean())
        brier_v = float(brier_multiclass(p, yi).mean())
        ll_v = float(log_loss_multiclass(p, yi).mean())

        # MAE/RMSE de gol: cada fila contribuye 2 predicciones (home y away).
        err_h = lam_i - yh_i.astype(float)
        err_a = mu_i - ya_i.astype(float)
        err_stack = np.concatenate([err_h, err_a])
        mae = float(np.mean(np.abs(err_stack)))
        rmse = float(np.sqrt(np.mean(err_stack ** 2)))

        rows.append(
            WFRowResult(
                fold=fold,
                cutoff=cutoff,
                model=model_name,
                stage_slice=slice_name,
                n_eval=int(mask.sum()),
                rps_mean=rps_v,
                brier_mean=brier_v,
                log_loss_mean=ll_v,
                mae_goals=mae,
                rmse_goals=rmse,
                ece_home=ece(p, yi, klass=0),
                ece_away=ece(p, yi, klass=2),
            )
        )
    return rows


def predict_probs(params: DCParams, features: pd.DataFrame) -> np.ndarray:
    """Compatibilidad: P(W/D/L) sólo del DC. Filas con equipos desconocidos → uniforme.

    Mantengo este símbolo público porque otros módulos lo importan.
    """
    lam, mu = _dc_lambda_mu(params, features)
    return _probs_from_lambdas(lam, mu, params.rho)


def walk_forward(
    features: pd.DataFrame,
    *,
    cutoffs: list[pd.Timestamp],
    horizon_days: int = 365,
    config: FitConfig | None = None,
    models: tuple[str, ...] = ("dc", "ml", "ens"),
    bayes_draws: int = 200,
    bayes_tune: int = 300,
    alpha_dc: float = 0.5,
    alpha_grid: tuple[float, ...] | None = None,
    ml_num_boost_round: int = 800,
    ml_lgb_params_override: dict | None = None,
    calibrate: bool = False,
    cal_fraction: float = 0.5,
    per_stage_calibrate: bool = False,
    min_stage_cal_n: int = 30,
) -> pd.DataFrame:
    """Walk-forward multi-modelo.

    Args:
        features: feature store completo.
        cutoffs: lista de fechas-corte.
        horizon_days: ventana de evaluación post-cutoff.
        config: hiperparams DC.
        models: cuales evaluar; subset de {"dc","ml","ens"}.
        alpha_dc: peso del DC en ensemble log-mean (resto va a ML→λ).
        ml_num_boost_round: cap del LightGBM por fold.
        calibrate: si True, divide cada test fold en (cal_fraction, 1-cal_fraction);
            usa la primera mitad para ajustar τ (temperature scaling) y reporta
            métricas calibradas sobre la segunda mitad.
        cal_fraction: fracción del test fold dedicada a calibrar.

    Returns:
        DataFrame en formato largo: una fila por (fold × model × stage_slice).
    """
    cfg = config or FitConfig(verbose=False)
    features = features.copy()
    features["match_date"] = pd.to_datetime(features["match_date"])

    rows: list[WFRowResult] = []
    for i, cutoff in enumerate(cutoffs):
        train = features[features["match_date"] < cutoff].dropna(
            subset=["home_goals", "away_goals"]
        )
        end = cutoff + pd.Timedelta(days=horizon_days)
        test = features[
            (features["match_date"] >= cutoff) & (features["match_date"] < end)
        ].dropna(subset=["home_goals", "away_goals"])
        if len(test) == 0:
            log.info("fold %d: cutoff=%s empty test, skip", i, cutoff.date())
            continue
        log.info(
            "fold %d: cutoff=%s train=%d test=%d models=%s",
            i, cutoff.date(), len(train), len(test), list(models),
        )

        # DC siempre — provee rho + cobertura de equipos para el score_matrix.
        dc_params = fit(train, asof=cutoff, config=cfg)
        rho = dc_params.rho
        lam_dc, mu_dc = _dc_lambda_mu(dc_params, test)

        # Bayes (point estimate de la posterior; MCMC reducido para velocidad).
        lam_b = mu_b = None
        if "bayes" in models:
            bcfg = BayesConfig(draws=bayes_draws, tune=bayes_tune, chains=2)
            posterior = fit_bayes(train, asof=cutoff, config=bcfg)
            lam_b, mu_b = predict_lambdas_bayes_batch(
                posterior,
                test["home_team"].tolist(),
                test["away_team"].tolist(),
                test["neutral_venue"].astype(bool).to_numpy(),
            )

        # ML→λ (entrenado en el mismo train).
        lam_ml = mu_ml = None
        ml_model: LambdaModel | None = None
        if "ml" in models or "ens" in models:
            ml_model = fit_lambda_model(
                train,
                num_boost_round=ml_num_boost_round,
                lgb_params_override=ml_lgb_params_override,
            )
            lam_ml, mu_ml = predict_lambdas_batch(ml_model, test)

        y_h = test["home_goals"].astype(int).to_numpy()
        y_a = test["away_goals"].astype(int).to_numpy()
        stages = test["stage"].astype(str).to_numpy()

        def _maybe_calibrate_and_record(  # noqa: B023 — closure used inline only
            model_name: str, probs: np.ndarray, lam: np.ndarray, mu: np.ndarray
        ) -> None:
            if not calibrate:
                rows.extend(_slice_metrics(
                    i, cutoff, model_name, probs, lam, mu, y_h, y_a, stages
                ))
                return
            n_total = len(probs)
            n_cal = int(n_total * cal_fraction)
            if n_cal < 30 or (n_total - n_cal) < 30:
                rows.extend(_slice_metrics(
                    i, cutoff, model_name, probs, lam, mu, y_h, y_a, stages
                ))
                return
            y_cal = np.array(
                [encode_result(int(h), int(a))
                 for h, a in zip(y_h[:n_cal], y_a[:n_cal], strict=True)]
            )
            # τ global (siempre se ajusta; sirve de fallback).
            cal_global = fit_temperature(probs[:n_cal], y_cal)
            cal_stages_subset = stages[:n_cal]

            # τ por stage_slice (opcional). Solo se ajusta si hay suficiente cal data.
            per_stage_cals: dict[str, "TemperatureCalibrator"] = {}  # type: ignore[name-defined]
            if per_stage_calibrate:
                for slice_name, stage_set in STAGE_SLICES.items():
                    if stage_set is None:
                        continue
                    mask = np.isin(cal_stages_subset, list(stage_set))
                    if mask.sum() >= min_stage_cal_n:
                        per_stage_cals[slice_name] = fit_temperature(
                            probs[:n_cal][mask], y_cal[mask]
                        )

            log.info("fold %d %s: τ_global=%.3f stage_τ={%s} (n_cal=%d)",
                     i, model_name, cal_global.temperature,
                     ",".join(f"{k}={v.temperature:.2f}" for k, v in per_stage_cals.items()),
                     n_cal)

            # Aplica per-stage τ o global τ a cada slice del eval subset.
            eval_probs = probs[n_cal:]
            eval_lam = lam[n_cal:]
            eval_mu = mu[n_cal:]
            eval_y_h = y_h[n_cal:]
            eval_y_a = y_a[n_cal:]
            eval_stages = stages[n_cal:]
            eval_y = np.array(
                [encode_result(int(h), int(a))
                 for h, a in zip(eval_y_h, eval_y_a, strict=True)]
            )
            for slice_name, stage_set in STAGE_SLICES.items():
                if stage_set is None:
                    # slice "all" usa τ global.
                    mask_e = np.ones(len(eval_y), dtype=bool)
                    cal_use = cal_global
                else:
                    mask_e = np.isin(eval_stages, list(stage_set))
                    cal_use = per_stage_cals.get(slice_name, cal_global)
                if mask_e.sum() == 0:
                    continue
                p_slice = cal_use.transform(eval_probs[mask_e])
                lam_slice = eval_lam[mask_e]
                mu_slice = eval_mu[mask_e]
                y_slice = eval_y[mask_e]
                yh_slice = eval_y_h[mask_e]
                ya_slice = eval_y_a[mask_e]
                rps_v = float(rps(p_slice, y_slice).mean())
                brier_v = float(brier_multiclass(p_slice, y_slice).mean())
                ll_v = float(log_loss_multiclass(p_slice, y_slice).mean())
                err_h = lam_slice - yh_slice.astype(float)
                err_a = mu_slice - ya_slice.astype(float)
                err_stack = np.concatenate([err_h, err_a])
                mae = float(np.mean(np.abs(err_stack)))
                rmse = float(np.sqrt(np.mean(err_stack ** 2)))
                rows.append(WFRowResult(
                    fold=i, cutoff=cutoff, model=model_name, stage_slice=slice_name,
                    n_eval=int(mask_e.sum()), rps_mean=rps_v, brier_mean=brier_v,
                    log_loss_mean=ll_v, mae_goals=mae, rmse_goals=rmse,
                    ece_home=ece(p_slice, y_slice, klass=0),
                    ece_away=ece(p_slice, y_slice, klass=2),
                ))

        if "dc" in models:
            probs_dc = _probs_from_lambdas(lam_dc, mu_dc, rho)
            _maybe_calibrate_and_record("dc", probs_dc, lam_dc, mu_dc)

        if "ml" in models and lam_ml is not None:
            probs_ml = _probs_from_lambdas(lam_ml, mu_ml, rho)
            _maybe_calibrate_and_record("ml", probs_ml, lam_ml, mu_ml)

        if "bayes" in models and lam_b is not None:
            probs_b = _probs_from_lambdas(lam_b, mu_b, rho)
            _maybe_calibrate_and_record("bayes", probs_b, lam_b, mu_b)

        if "ens" in models and lam_ml is not None:
            lam_en = blend_lambda_vectors(lam_dc, lam_ml, alpha=alpha_dc)
            mu_en = blend_lambda_vectors(mu_dc, mu_ml, alpha=alpha_dc)
            probs_en = _probs_from_lambdas(lam_en, mu_en, rho)
            _maybe_calibrate_and_record("ens", probs_en, lam_en, mu_en)

        if alpha_grid is not None and lam_ml is not None:
            for a in alpha_grid:
                lam_a = blend_lambda_vectors(lam_dc, lam_ml, alpha=float(a))
                mu_a = blend_lambda_vectors(mu_dc, mu_ml, alpha=float(a))
                probs_a = _probs_from_lambdas(lam_a, mu_a, rho)
                _maybe_calibrate_and_record(f"ens_a{a:.2f}", probs_a, lam_a, mu_a)

    return pd.DataFrame([r.__dict__ for r in rows])


def summarize(out: pd.DataFrame, *, slice_name: str = "all") -> pd.DataFrame:
    """Promedio por modelo sobre folds, para un slice dado."""
    sub = out[out["stage_slice"] == slice_name]
    if sub.empty:
        return sub
    agg = (
        sub.groupby("model")
        .agg(
            n_eval=("n_eval", "sum"),
            rps=("rps_mean", "mean"),
            brier=("brier_mean", "mean"),
            log_loss=("log_loss_mean", "mean"),
            mae_goals=("mae_goals", "mean"),
            rmse_goals=("rmse_goals", "mean"),
            ece_home=("ece_home", "mean"),
            ece_away=("ece_away", "mean"),
        )
        .reset_index()
        .sort_values("rps")
    )
    return agg
