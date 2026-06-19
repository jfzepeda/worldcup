"""Métricas para predicción W/D/L y marcadores."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Orden canónico de clases: 0=home_win, 1=draw, 2=away_win
CLASSES = ("home_win", "draw", "away_win")


def encode_result(home_goals: int, away_goals: int) -> int:
    if home_goals > away_goals:
        return 0
    if home_goals < away_goals:
        return 2
    return 1


def rps(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Ranked Probability Score multiclase para 3 clases ordenadas.

    Args:
        probs: shape (n_samples, 3) en orden (home_win, draw, away_win), suma=1.
        y_true: shape (n_samples,), valores en {0,1,2}.

    Returns:
        Array de RPS por muestra. RPS bajo = mejor.
    """
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    n, k = probs.shape
    assert k == 3, f"RPS expects 3 classes, got {k}"
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    cum_p = np.cumsum(probs, axis=1)
    cum_o = np.cumsum(onehot, axis=1)
    return np.sum((cum_p - cum_o) ** 2, axis=1) / (k - 1)


def brier_multiclass(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Brier multiclase: Σ (p_k - o_k)^2 sobre clases."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    n, k = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    return np.sum((probs - onehot) ** 2, axis=1)


def log_loss_multiclass(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    probs = np.clip(np.asarray(probs, dtype=float), eps, 1.0)
    y_true = np.asarray(y_true, dtype=int)
    return -np.log(probs[np.arange(len(y_true)), y_true])


def reliability(probs: np.ndarray, y_true: np.ndarray, *,
                klass: int = 0, bins: int = 10) -> pd.DataFrame:
    """Devuelve buckets de calibración para la clase `klass`.

    Cada bucket: (centro_predicho, frecuencia_observada, n, gap).
    """
    p = np.asarray(probs)[:, klass]
    y = (np.asarray(y_true) == klass).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < bins - 1 else p <= hi)
        if m.sum() == 0:
            continue
        out.append({
            "bucket_lo": lo,
            "bucket_hi": hi,
            "pred_mean": float(p[m].mean()),
            "obs_freq": float(y[m].mean()),
            "n": int(m.sum()),
            "gap": float(y[m].mean() - p[m].mean()),
        })
    return pd.DataFrame(out)


def ece(probs: np.ndarray, y_true: np.ndarray, *, klass: int = 0, bins: int = 10) -> float:
    """Expected Calibration Error para una clase (promedio ponderado de |gap| por bucket)."""
    rel = reliability(probs, y_true, klass=klass, bins=bins)
    if rel.empty:
        return float("nan")
    return float(((rel["n"] / rel["n"].sum()) * rel["gap"].abs()).sum())


def deoverround_3way(odds_h: np.ndarray, odds_d: np.ndarray, odds_a: np.ndarray) -> np.ndarray:
    """Convierte 3 cuotas decimales a probabilidades sin margen (suma 1).

    Implementación: dividir 1/odds entre la suma → forma básica. Para precisión mayor
    se usaría Shin/Power method, pero la diferencia es <1pp en 3-way típico.
    """
    inv = np.stack([1.0 / odds_h, 1.0 / odds_d, 1.0 / odds_a], axis=1)
    return inv / inv.sum(axis=1, keepdims=True)
