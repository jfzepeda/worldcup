"""Modelo bayesiano jerárquico con PyMC.

Especificación
--------------
Para cada equipo i:
    attack_i  ~ μ_att + σ_att · ã_i      (centrado para identificación)
    defense_i ~ μ_def + σ_def · d̃_i

Para cada partido m:
    λ_m = exp( attack_{home_m} − defense_{away_m} + h · I[no neutral_m] )
    μ_m = exp( attack_{away_m} − defense_{home_m} )
    y_h_m ~ Poisson(λ_m)   ponderado por w_m
    y_a_m ~ Poisson(μ_m)   ponderado por w_m

w_m es el peso de decaimiento exponencial (half-life, igual que en DC) e implementado
como `pm.Potential` con `Σ w · log p`.

La identificación se impone restando la media de los `*_raw` antes de escalar por σ.

A diferencia del notebook compartido, este modelo **no se alimenta de los ratings DC
del entrenamiento** (que estaban contaminados temporalmente). En su lugar, los priors
son no-informativos y la posterior se entrena sobre los partidos point-in-time.

Inferencia
----------
Para cada draw posterior s y para cada par (home, away), se calcula la matriz
Poisson, se aplica la corrección DC τ con el ρ del modelo paramétrico ya ajustado
y se promedia sobre draws → posterior predictive distribution sobre marcadores.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

from ..logging_utils import get_logger
from .dixon_coles import score_matrix

log = get_logger(__name__)


@dataclass
class BayesConfig:
    half_life_days: float = 547.0
    train_lookback_years: float = 4.0
    min_team_matches: int = 15
    home_adv_mu: float = 0.25
    home_adv_sigma: float = 0.10
    draws: int = 1000
    tune: int = 1000
    chains: int = 2
    target_accept: float = 0.92
    seed: int = 42


@dataclass
class BayesPosterior:
    teams: list[str]
    team_index: dict[str, int]
    # Posterior samples; shape (n_samples,) o (n_teams, n_samples)
    attack_samples: np.ndarray
    defense_samples: np.ndarray
    home_adv_samples: np.ndarray
    diagnostics: pd.DataFrame  # resumen arviz


def fit_bayes(
    features: pd.DataFrame,
    *,
    asof: pd.Timestamp | None = None,
    config: BayesConfig | None = None,
) -> BayesPosterior:
    """Entrena el modelo bayesiano sobre el feature store point-in-time."""
    cfg = config or BayesConfig()
    df = features.dropna(subset=["home_goals", "away_goals"]).copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    if asof is None:
        asof = df["match_date"].max()
    asof = pd.to_datetime(asof)

    start = asof - pd.Timedelta(days=int(cfg.train_lookback_years * 365.25))
    df = df[(df["match_date"] >= start) & (df["match_date"] < asof)]

    counts = pd.concat([df["home_team"], df["away_team"]]).value_counts()
    keep = set(counts[counts >= cfg.min_team_matches].index)
    df = df[df["home_team"].isin(keep) & df["away_team"].isin(keep)]
    teams = sorted(keep)
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    log.info("fit_bayes: matches=%d teams=%d asof=%s", len(df), n, asof.date())

    hi = df["home_team"].map(idx).to_numpy()
    ai = df["away_team"].map(idx).to_numpy()
    h = df["home_goals"].astype(int).to_numpy()
    a = df["away_goals"].astype(int).to_numpy()
    lm = (~df["neutral_venue"].astype(bool)).astype(float).to_numpy()

    age_days = (asof - df["match_date"]).dt.days.to_numpy()
    w = 0.5 ** (age_days / cfg.half_life_days)

    with pm.Model():
        mu_att = pm.Normal("mu_att", 0.0, 0.5)
        mu_def = pm.Normal("mu_def", 0.0, 0.5)
        sigma_att = pm.HalfNormal("sigma_att", 0.5)
        sigma_def = pm.HalfNormal("sigma_def", 0.5)

        att_raw = pm.Normal("att_raw", 0.0, 1.0, shape=n)
        def_raw = pm.Normal("def_raw", 0.0, 1.0, shape=n)

        attack = pm.Deterministic(
            "attack", mu_att + sigma_att * (att_raw - pm.math.mean(att_raw))
        )
        defense = pm.Deterministic(
            "defense", mu_def + sigma_def * (def_raw - pm.math.mean(def_raw))
        )
        home_adv = pm.Normal("home_adv", cfg.home_adv_mu, cfg.home_adv_sigma)

        lam = pm.math.exp(attack[hi] - defense[ai] + home_adv * lm)
        mu = pm.math.exp(attack[ai] - defense[hi])

        logp_h = pm.logp(pm.Poisson.dist(mu=lam), h)
        logp_a = pm.logp(pm.Poisson.dist(mu=mu), a)
        pm.Potential("weighted_likelihood", pm.math.sum(w * (logp_h + logp_a)))

        trace = pm.sample(
            draws=cfg.draws,
            tune=cfg.tune,
            chains=cfg.chains,
            target_accept=cfg.target_accept,
            random_seed=cfg.seed,
            progressbar=False,
            compute_convergence_checks=True,
        )

    import arviz as az
    diag = az.summary(trace, var_names=["mu_att", "mu_def", "sigma_att", "sigma_def",
                                         "home_adv"], round_to=4)

    posterior = trace.posterior
    attack_s = posterior["attack"].stack(sample=("chain", "draw")).values  # (n_teams, S)
    defense_s = posterior["defense"].stack(sample=("chain", "draw")).values
    home_adv_s = posterior["home_adv"].stack(sample=("chain", "draw")).values  # (S,)

    log.info("bayes diagnostics:\n%s", diag.to_string())
    return BayesPosterior(
        teams=teams,
        team_index=idx,
        attack_samples=attack_s,
        defense_samples=defense_s,
        home_adv_samples=home_adv_s,
        diagnostics=diag,
    )


def predict_lambdas_bayes_batch(
    posterior: BayesPosterior,
    home_teams: list[str],
    away_teams: list[str],
    neutral: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched point estimates (posterior mean) de (λ, μ) para n partidos.

    Mucho más rápido que `predict_match_bayes` para evaluación walk-forward; pierde
    los CIs (los queremos en inferencia, no en eval de loss medio).

    Equipos no vistos en el universo Bayes → ataque/defensa = 0.0 (fallback honesto).
    """
    att_mean = posterior.attack_samples.mean(axis=1)
    def_mean = posterior.defense_samples.mean(axis=1)
    h_adv_mean = float(posterior.home_adv_samples.mean())

    n = len(home_teams)
    att_h = np.zeros(n)
    def_h = np.zeros(n)
    att_a = np.zeros(n)
    def_a = np.zeros(n)
    for i, (h, a) in enumerate(zip(home_teams, away_teams, strict=True)):
        ih = posterior.team_index.get(h, None)
        ia = posterior.team_index.get(a, None)
        att_h[i] = att_mean[ih] if ih is not None else 0.0
        def_h[i] = def_mean[ih] if ih is not None else 0.0
        att_a[i] = att_mean[ia] if ia is not None else 0.0
        def_a[i] = def_mean[ia] if ia is not None else 0.0
    lm = (~np.asarray(neutral, dtype=bool)).astype(float)
    lam = np.exp(att_h - def_a + h_adv_mean * lm)
    mu = np.exp(att_a - def_h)
    return lam, mu


def predict_match_bayes(
    posterior: BayesPosterior,
    home_team: str,
    away_team: str,
    *,
    neutral: bool,
    rho: float = -0.09,
    max_goals: int = 10,
) -> dict:
    """Posterior predictive distribution sobre marcadores para un partido.

    Para cada draw s: construye matriz Poisson, aplica τ con ρ fijo, normaliza.
    Devuelve la media sobre draws + intervalos de credibilidad para λ y μ.
    """
    if home_team not in posterior.team_index:
        raise KeyError(f"{home_team} no está en el universo Bayes")
    if away_team not in posterior.team_index:
        raise KeyError(f"{away_team} no está en el universo Bayes")

    ih = posterior.team_index[home_team]
    ia = posterior.team_index[away_team]
    lm = 0.0 if neutral else 1.0

    att_h = posterior.attack_samples[ih]
    att_a = posterior.attack_samples[ia]
    def_h = posterior.defense_samples[ih]
    def_a = posterior.defense_samples[ia]
    h_adv = posterior.home_adv_samples

    lam_s = np.exp(att_h - def_a + h_adv * lm)
    mu_s = np.exp(att_a - def_h)

    # Promedio de matrices con corrección DC aplicada por draw
    mats = np.zeros((max_goals + 1, max_goals + 1))
    n_samples = len(lam_s)
    for s in range(n_samples):
        mats += score_matrix(float(lam_s[s]), float(mu_s[s]), rho, max_goals=max_goals)
    mats /= n_samples

    return {
        "matrix": mats,
        "lam_samples": lam_s,
        "mu_samples": mu_s,
        "lam_mean": float(lam_s.mean()),
        "lam_q05": float(np.percentile(lam_s, 5)),
        "lam_q95": float(np.percentile(lam_s, 95)),
        "mu_mean": float(mu_s.mean()),
        "mu_q05": float(np.percentile(mu_s, 5)),
        "mu_q95": float(np.percentile(mu_s, 95)),
    }
