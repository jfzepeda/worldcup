"""Dixon-Coles (1997) con decaimiento temporal y MLE penalizada.

Modelo
------
Para un partido entre `home` y `away`:

    λ = exp( attack_home + defense_away + γ · 1[no_neutral] )
    μ = exp( attack_away + defense_home )

con corrección DC sobre las celdas (0,0), (0,1), (1,0), (1,1):

    τ(a, b; λ, μ, ρ) = {1 - λ μ ρ,  1 + λ ρ,  1 + μ ρ,  1 - ρ, ...}

Verosimilitud (log) ponderada por recencia:

    ℓ = Σ_m w_m [ log τ(h_m, a_m; λ_m, μ_m, ρ) + log Pois(h_m | λ_m) + log Pois(a_m | μ_m) ]
    w_m = exp(- ξ · (T - t_m))      (decaimiento exponencial, T = fecha de referencia)

Identificación: imponemos sum(attack) = 0 y sum(defense) = 0 vía penalización L2 ligera.

Inferencia: `score_matrix` × `result_probs` ya conocidos.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from ..logging_utils import get_logger

log = get_logger(__name__)


def _log_poisson_pmf(k: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """log P(K=k | λ) sin scipy.stats (vectorizado y rápido)."""
    k = np.asarray(k, dtype=float)
    lam = np.maximum(np.asarray(lam, dtype=float), 1e-12)
    return k * np.log(lam) - lam - gammaln(k + 1.0)


def _log_tau(h: np.ndarray, a: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float
             ) -> np.ndarray:
    """log τ vectorizado. Se trunca a un piso para evitar log(<=0) si rho es extremo."""
    tau = np.ones_like(lam)

    mask = (h == 0) & (a == 0)
    tau = np.where(mask, 1.0 - lam * mu * rho, tau)

    mask = (h == 0) & (a == 1)
    tau = np.where(mask, 1.0 + lam * rho, tau)

    mask = (h == 1) & (a == 0)
    tau = np.where(mask, 1.0 + mu * rho, tau)

    mask = (h == 1) & (a == 1)
    tau = np.where(mask, 1.0 - rho, tau)

    return np.log(np.maximum(tau, 1e-10))


@dataclass
class DCParams:
    teams: list[str]
    attack: np.ndarray          # shape (N,)
    defense: np.ndarray         # shape (N,)
    gamma: float                # home advantage (en log-scale)
    rho: float                  # corrección DC

    team_index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.team_index:
            self.team_index = {t: i for i, t in enumerate(self.teams)}

    def lambda_mu(
        self,
        home: str | list[str],
        away: str | list[str],
        neutral: bool | list[bool] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calcula (λ, μ) para uno o varios partidos. Equipos no vistos → attack=defense=0."""
        home_list = [home] if isinstance(home, str) else list(home)
        away_list = [away] if isinstance(away, str) else list(away)
        neutral_arr = np.atleast_1d(np.asarray(neutral, dtype=bool))

        ih = np.array([self.team_index.get(t, -1) for t in home_list])
        ia = np.array([self.team_index.get(t, -1) for t in away_list])
        ah = np.where(ih >= 0, self.attack[ih.clip(min=0)], 0.0)
        dh = np.where(ih >= 0, self.defense[ih.clip(min=0)], 0.0)
        aa = np.where(ia >= 0, self.attack[ia.clip(min=0)], 0.0)
        da = np.where(ia >= 0, self.defense[ia.clip(min=0)], 0.0)

        gamma_eff = np.where(neutral_arr, 0.0, self.gamma)
        lam = np.exp(ah + da + gamma_eff)
        mu = np.exp(aa + dh)
        return lam, mu


_IMPORTANCE_BY_TIER = {
    "world_cup": 1.0,
    "continental_final": 0.85,
    "wc_qualifier": 0.60,
    "continental_qualifier": 0.60,
    "nations_league": 0.60,
    "friendly": 0.30,
    "other": 0.50,
}


def _importance_weight(competition: str) -> float:
    """Peso por tier de competición. Espejo de `elo._k_factor` pero normalizado a [0,1]."""
    t = competition.lower()
    if "world cup" in t and "qualif" in t:
        return _IMPORTANCE_BY_TIER["wc_qualifier"]
    if "world cup" in t:
        return _IMPORTANCE_BY_TIER["world_cup"]
    if "nations league" in t:
        return _IMPORTANCE_BY_TIER["nations_league"]
    if any(c in t for c in (
        "copa américa", "copa america", "uefa euro", "euro ",
        "afcon", "africa cup of nations", "asian cup", "gold cup",
        "ofc nations cup", "concacaf championship",
    )):
        if "qualif" in t:
            return _IMPORTANCE_BY_TIER["continental_qualifier"]
        return _IMPORTANCE_BY_TIER["continental_final"]
    if "friendly" in t:
        return _IMPORTANCE_BY_TIER["friendly"]
    return _IMPORTANCE_BY_TIER["other"]


@dataclass
class FitConfig:
    half_life_days: float = 365.0    # 1 año
    min_team_matches: int = 20       # filtra equipos casi sin historial
    train_lookback_years: int | None = 10  # ventana de entrenamiento; None = todo
    l2_attack_defense: float = 1e-5  # regularización mínima (solo identificación)
    max_goals: int = 8
    max_iter: int = 300
    verbose: bool = True
    importance_weighting: bool = False  # pondera por tier de competición; OFF mejora WF


def fit(
    features: pd.DataFrame,
    *,
    asof: pd.Timestamp | None = None,
    config: FitConfig | None = None,
) -> DCParams:
    """Estima parámetros DC con MLE penalizada.

    Args:
        features: feature store con columnas `home_team`, `away_team`, `match_date`,
            `neutral_venue`, `home_goals`, `away_goals`. Filtra automáticamente filas
            sin marcador.
        asof: fecha de referencia para el decaimiento exponencial (por defecto, max
            match_date observada).
        config: hiperparámetros.

    Returns:
        DCParams con los parámetros ajustados.
    """
    cfg = config or FitConfig()
    df = features.dropna(subset=["home_goals", "away_goals"]).copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    if asof is None:
        asof = df["match_date"].max()
    asof = pd.to_datetime(asof)

    if cfg.train_lookback_years is not None:
        start = asof - pd.Timedelta(days=int(cfg.train_lookback_years * 365.25))
        df = df[df["match_date"] >= start]

    # Filtra equipos con pocos partidos.
    team_counts = pd.concat([df["home_team"], df["away_team"]]).value_counts()
    valid_teams = set(team_counts[team_counts >= cfg.min_team_matches].index)
    df = df[df["home_team"].isin(valid_teams) & df["away_team"].isin(valid_teams)]
    teams = sorted(valid_teams)
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    log.info("fit DC: matches=%d teams=%d asof=%s", len(df), n, asof.date())

    # Vectorización: índices de equipo por partido
    ih = df["home_team"].map(idx).to_numpy()
    ia = df["away_team"].map(idx).to_numpy()
    h = df["home_goals"].astype(int).to_numpy()
    a = df["away_goals"].astype(int).to_numpy()
    neutral = df["neutral_venue"].astype(bool).to_numpy()

    # Pesos por recencia + importancia (opcional) por tier de competición.
    age_days = (asof - df["match_date"]).dt.days.to_numpy()
    xi = np.log(2.0) / cfg.half_life_days
    w = np.exp(-xi * age_days)
    if cfg.importance_weighting:
        w_imp = df["competition"].map(_importance_weight).to_numpy()
        w = w * w_imp

    # Inicialización: attack ≈ log(gf_team / gf_global), defense ≈ log(ga_team / ga_global).
    # Pondera por recencia para coherencia con la verosimilitud.
    df_w = df.assign(_w=w)
    home_perspective = df_w[["home_team", "home_goals", "away_goals", "_w"]].rename(
        columns={"home_team": "team", "home_goals": "gf", "away_goals": "ga"})
    away_perspective = df_w[["away_team", "away_goals", "home_goals", "_w"]].rename(
        columns={"away_team": "team", "away_goals": "gf", "home_goals": "ga"})
    both = pd.concat([home_perspective, away_perspective], ignore_index=True)
    both["gf_w"] = both["gf"] * both["_w"]
    both["ga_w"] = both["ga"] * both["_w"]
    agg = both.groupby("team").agg(gf_w=("gf_w", "sum"), ga_w=("ga_w", "sum"),
                                   w_sum=("_w", "sum")).reset_index()
    agg["gf_avg"] = agg["gf_w"] / agg["w_sum"]
    agg["ga_avg"] = agg["ga_w"] / agg["w_sum"]
    gf_global = both["gf_w"].sum() / both["_w"].sum()

    init_attack = np.zeros(n)
    init_defense = np.zeros(n)
    for _, r in agg.iterrows():
        i = idx.get(r["team"])
        if i is None:
            continue
        init_attack[i] = np.log(max(r["gf_avg"], 0.1) / gf_global)
        init_defense[i] = np.log(max(r["ga_avg"], 0.1) / gf_global)
    init_attack -= init_attack.mean()
    init_defense -= init_defense.mean()

    n_params = 2 * n + 2
    x0 = np.zeros(n_params)
    x0[:n] = init_attack
    x0[n : 2 * n] = init_defense
    x0[-2] = 0.25  # gamma inicial (ventaja de campo razonable en log-scale)
    x0[-1] = -0.13  # rho inicial (valor original Dixon-Coles)

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        attack = x[:n]
        defense = x[n : 2 * n]
        gamma = x[-2]
        rho = x[-1]
        return attack, defense, gamma, rho

    def neg_log_lik(x: np.ndarray) -> float:
        attack, defense, gamma, rho = unpack(x)
        gamma_eff = np.where(neutral, 0.0, gamma)
        lam = np.exp(attack[ih] + defense[ia] + gamma_eff)
        mu = np.exp(attack[ia] + defense[ih])

        log_lik = (
            _log_tau(h, a, lam, mu, rho)
            + _log_poisson_pmf(h, lam)
            + _log_poisson_pmf(a, mu)
        )
        nll = -np.sum(w * log_lik)
        # Penalización L2 (identificación + estabilidad)
        nll += cfg.l2_attack_defense * (np.sum(attack ** 2) + np.sum(defense ** 2))
        return nll

    bounds = [(-3.0, 3.0)] * (2 * n) + [(0.0, 1.0), (-0.5, 0.5)]
    res = minimize(
        neg_log_lik,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": cfg.max_iter,
            "maxfun": max(50_000, cfg.max_iter * (2 * n + 2) * 2),
            "ftol": 1e-8,
            "gtol": 1e-6,
        },
    )
    if cfg.verbose:
        log.info("optimizer: status=%s msg=%s nit=%d fun=%.2f",
                 res.status, res.message, res.nit, res.fun)

    attack, defense, gamma, rho = unpack(res.x)
    # Re-centrar (identificación: suma=0)
    attack = attack - attack.mean()
    defense = defense - defense.mean()

    return DCParams(teams=teams, attack=attack, defense=defense, gamma=float(gamma),
                    rho=float(rho))


def score_matrix(lam: float, mu: float, rho: float, max_goals: int = 8) -> np.ndarray:
    """Matriz [h+1, a+1] de prob. de marcador, con corrección DC, renormalizada."""
    # Poisson pmf manual para no depender de scipy.stats en hot path
    h_range = np.arange(max_goals + 1)
    log_h = h_range * np.log(max(lam, 1e-12)) - lam - gammaln(h_range + 1.0)
    log_a = h_range * np.log(max(mu, 1e-12)) - mu - gammaln(h_range + 1.0)
    base = np.exp(np.add.outer(log_h, log_a))

    # Corrección DC sobre marcadores bajos
    base[0, 0] *= (1.0 - lam * mu * rho)
    base[0, 1] *= (1.0 + lam * rho)
    base[1, 0] *= (1.0 + mu * rho)
    base[1, 1] *= (1.0 - rho)
    base = np.clip(base, 0.0, None)
    s = base.sum()
    return base / s if s > 0 else base


def result_probs(matrix: np.ndarray) -> dict[str, float]:
    """Marginaliza la matriz en {home_win, draw, away_win}."""
    return {
        "home_win": float(np.tril(matrix, -1).sum()),
        "draw": float(np.trace(matrix)),
        "away_win": float(np.triu(matrix, 1).sum()),
    }


def derived_markets(matrix: np.ndarray) -> dict[str, float]:
    """Mercados habituales derivados de la matriz de marcadores."""
    n = matrix.shape[0]
    h, a = np.indices((n, n))
    total = h + a
    btts = float(matrix[1:, 1:].sum())
    over_15 = float(matrix[total > 1.5].sum())
    over_25 = float(matrix[total > 2.5].sum())
    over_35 = float(matrix[total > 3.5].sum())
    return {
        "btts": btts,
        "over_1_5": over_15,
        "over_2_5": over_25,
        "over_3_5": over_35,
    }


def top_scorelines(matrix: np.ndarray, k: int = 5) -> list[tuple[int, int, float]]:
    flat = matrix.flatten()
    top = np.argsort(flat)[::-1][:k]
    n = matrix.shape[0]
    return [(int(i // n), int(i % n), float(flat[i])) for i in top]
