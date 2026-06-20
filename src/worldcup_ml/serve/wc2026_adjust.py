"""Capa de ajuste post-hoc para fixtures del Mundial 2026.

Aplica un multiplicador `exp(Σ wᵢ · zᵢ)` sobre `(λ_home, λ_away)` antes de pasar
a `score_matrix`. Las features vienen de `features/wc2026_context.py` (snapshot
de squad + contexto físico). Si faltan datos, los componentes correspondientes
se omiten silenciosamente (no se rompe la predicción base).

Fuera del rango temporal del Mundial 2026 (junio-julio 2026) no debería usarse
— la integración en `predict.py`/`compare_models.py` lo decide vía flag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..features.wc2026_context import (
    FixtureContext,
    squad_zscores,
)
from ..logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class AdjustCoefs:
    """Coeficientes del ajuste log-λ.

    Defaults derivados de literatura aplicada (altitud ~3% por cada 1000 m
    sobre nivel del mar para el visitante; gap de squad value ~0.05 en log-λ
    por desviación estándar). Editables en runtime.
    """

    # Squad differential — se aplica simétrico (home +, away −).
    squad_value: float = 0.05      # por unidad de z
    pct_top5: float = 0.03         # por unidad de z
    avg_caps: float = 0.02         # por unidad de z

    # Altitud — solo λ_away, negativo. Centrado en `altitude_sl_baseline_m`.
    altitude_sl_baseline_m: float = 1000.0
    altitude_per_1000m: float = -0.098  # calibrado Poisson GLM, n=256 WC matches

    # Viaje — solo λ_away, negativo. Por cada 1000 km de viaje extra vs home.
    travel_per_1000km: float = -0.05

    # Descanso — home +, away −. Por día de ventaja relativa.
    rest_days: float = 0.0051  # calibrado Poisson GLM joint stack, n=256 WC matches

    # Cap absoluto sobre |log_delta| por lado (≈ ±50 % en λ con 0.40).
    log_cap: float = 0.40


@dataclass
class AdjustmentResult:
    lam_home: float
    lam_away: float
    log_delta_home: float
    log_delta_away: float
    components: dict[str, float] = field(default_factory=dict)
    applied: bool = False


def _safe_z(team: str, col: str) -> float | None:
    z = squad_zscores()
    if team not in z.index or col not in z.columns:
        return None
    val = z.at[team, col]
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return float(val)


def adjust_lambdas(
    lam_home: float,
    lam_away: float,
    home_team: str,
    away_team: str,
    fixture_ctx: FixtureContext | None = None,
    coefs: AdjustCoefs | None = None,
) -> AdjustmentResult:
    """Aplica el ajuste multiplicativo. Degrada por componente si falta data.

    Retorna un `AdjustmentResult` con λ ajustados, deltas en log-space y un
    desglose por feature. `applied=False` si ningún componente pudo aplicarse.
    """
    cfs = coefs or AdjustCoefs()
    components: dict[str, float] = {}

    # --- Squad differentials (simétrico) ---
    squad_cols = [
        ("z_squad_market_value_eur_m", cfs.squad_value, "squad_value"),
        ("z_pct_top5_league", cfs.pct_top5, "pct_top5"),
        ("z_avg_caps", cfs.avg_caps, "avg_caps"),
    ]
    sym_log = 0.0  # contribución simétrica al gap (home +, away −)
    for col, w, label in squad_cols:
        zh = _safe_z(home_team, col)
        za = _safe_z(away_team, col)
        if zh is None or za is None:
            continue
        contrib = w * (zh - za)
        sym_log += contrib
        components[label] = contrib

    # --- Componentes que vienen del fixture context ---
    away_only_log = 0.0   # afecta solo λ_away
    rest_log_home = 0.0   # solo λ_home (+)
    rest_log_away = 0.0   # solo λ_away (−)
    if fixture_ctx is not None:
        # Altitud (centrada).
        alt_z = (fixture_ctx.altitude_m - cfs.altitude_sl_baseline_m) / 1000.0
        alt_contrib = cfs.altitude_per_1000m * alt_z
        away_only_log += alt_contrib
        components["altitude"] = alt_contrib

        # Viaje asimétrico.
        travel_z = fixture_ctx.travel_diff_km / 1000.0
        travel_contrib = cfs.travel_per_1000km * travel_z
        away_only_log += travel_contrib
        components["travel"] = travel_contrib

        # Descanso relativo.
        rest_contrib = cfs.rest_days * fixture_ctx.rest_days_diff
        rest_log_home = +rest_contrib
        rest_log_away = -rest_contrib
        components["rest_days"] = rest_contrib

    log_delta_home = +sym_log + rest_log_home
    log_delta_away = -sym_log + away_only_log + rest_log_away

    # Cap por lado.
    cap = abs(cfs.log_cap)
    log_delta_home = max(-cap, min(cap, log_delta_home))
    log_delta_away = max(-cap, min(cap, log_delta_away))

    applied = bool(components)
    lam_home_adj = lam_home * math.exp(log_delta_home) if applied else lam_home
    lam_away_adj = lam_away * math.exp(log_delta_away) if applied else lam_away

    return AdjustmentResult(
        lam_home=float(lam_home_adj),
        lam_away=float(lam_away_adj),
        log_delta_home=float(log_delta_home),
        log_delta_away=float(log_delta_away),
        components=components,
        applied=applied,
    )
