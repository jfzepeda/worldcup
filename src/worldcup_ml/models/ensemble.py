"""Ensemble: combina λ del paramétrico (DC) y de la capa ML→λ.

Estrategia inicial: media ponderada de los logs de λ (más robusta que la media aritmética
para conteos):
    log λ_ens = α · log λ_dc + (1 − α) · log λ_ml

α se elige por RPS en validación temporal (ver eval/walk_forward). Por defecto 0.6
(favorece al paramétrico, que es más estable con datos escasos).

La matriz de marcadores se sigue construyendo con la corrección DC (ρ del DC fit).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class EnsembleConfig:
    alpha_dc: float = 0.5


def blend_lambdas(lam_dc: float, lam_ml: float, alpha: float = 0.5) -> float:
    """Media ponderada en log-scale."""
    lam_dc = max(lam_dc, 1e-6)
    lam_ml = max(lam_ml, 1e-6)
    return math.exp(alpha * math.log(lam_dc) + (1 - alpha) * math.log(lam_ml))


def blend_lambda_vectors(
    lam_dc: np.ndarray, lam_ml: np.ndarray, alpha: float = 0.5,
) -> np.ndarray:
    lam_dc = np.maximum(lam_dc, 1e-6)
    lam_ml = np.maximum(lam_ml, 1e-6)
    return np.exp(alpha * np.log(lam_dc) + (1 - alpha) * np.log(lam_ml))
