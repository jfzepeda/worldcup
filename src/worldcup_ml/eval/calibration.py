"""Calibración de probabilidades W/D/L mediante temperature scaling.

Para los validation sets pequeños (cientos de partidos por fold) preferimos un
calibrador con un solo parámetro (τ > 0) sobre isotonic regression (multi-bucket,
prone a overfit con n bajo).

Funcionamiento
--------------
    p_cal_k = softmax(log(p_k) / τ)
con τ encontrado por minimización numérica del log-loss sobre el set de calibración.

- τ < 1: hace las probabilidades más extremas (modelo sub-confianza).
- τ > 1: hace las probabilidades más suaves (modelo sobre-confianza).
- τ = 1: identidad.

Aplicación recomendada: fit por (modelo, slice) si los slices tienen patrones de
calibración distintos; o un único τ por modelo si el dataset es escaso.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from .metrics import log_loss_multiclass


@dataclass
class TemperatureCalibrator:
    temperature: float = 1.0

    def to_dict(self) -> dict:
        return {"temperature": float(self.temperature), "method": "temperature_scaling"}

    @classmethod
    def from_dict(cls, d: dict) -> TemperatureCalibrator:
        return cls(temperature=float(d["temperature"]))

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if abs(self.temperature - 1.0) < 1e-9:
            return probs
        p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
        log_p = np.log(p) / self.temperature
        # softmax estable: resta el max por fila
        log_p -= log_p.max(axis=1, keepdims=True)
        e = np.exp(log_p)
        return e / e.sum(axis=1, keepdims=True)


@dataclass
class IsotonicCalibrator:
    """One-vs-rest isotonic regression sobre las 3 clases W/D/L.

    Para cada clase k, ajusta p_cal_k = iso_k(p_raw_k) con iso_k monotónica. Después
    renormaliza para que sumen 1. Más expresivo que τ pero requiere más data
    (≥150 partidos por lado para ser estable). Recomendado solo cuando hay cal
    set grande (≥500 partidos) o se reduce a 2 clases.
    """

    irs: list[IsotonicRegression] = field(default_factory=list)

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.irs:
            return probs
        p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
        cal = np.zeros_like(p)
        for k in range(p.shape[1]):
            cal[:, k] = self.irs[k].predict(p[:, k])
        cal = np.clip(cal, 1e-12, 1.0)
        return cal / cal.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict:
        return {
            "method": "isotonic",
            "knots": [{"X": ir.X_thresholds_.tolist(), "y": ir.y_thresholds_.tolist()}
                      for ir in self.irs],
        }

    @classmethod
    def from_dict(cls, d: dict) -> IsotonicCalibrator:
        irs = []
        for knot in d.get("knots", []):
            ir = IsotonicRegression(out_of_bounds="clip")
            X = np.asarray(knot["X"], dtype=float)
            y = np.asarray(knot["y"], dtype=float)
            ir.fit(X, y)
            irs.append(ir)
        return cls(irs=irs)


def fit_isotonic(probs: np.ndarray, y_true: np.ndarray) -> IsotonicCalibrator:
    """Ajusta one-vs-rest isotonic. Requiere n suficiente (idealmente ≥500)."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    assert probs.ndim == 2 and probs.shape[1] == 3
    irs: list[IsotonicRegression] = []
    for k in range(3):
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        ir.fit(probs[:, k], (y_true == k).astype(float))
        irs.append(ir)
    return IsotonicCalibrator(irs=irs)


def fit_temperature(
    probs: np.ndarray, y_true: np.ndarray, *, bounds: tuple[float, float] = (0.1, 10.0)
) -> TemperatureCalibrator:
    """Encuentra τ que minimiza el log-loss multiclase."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    assert probs.ndim == 2 and probs.shape[1] == 3

    def loss(t: float) -> float:
        cal = TemperatureCalibrator(temperature=float(t)).transform(probs)
        return float(log_loss_multiclass(cal, y_true).mean())

    res = minimize_scalar(loss, bounds=bounds, method="bounded",
                          options={"xatol": 1e-4})
    return TemperatureCalibrator(temperature=float(res.x))


def calibrate_walk_forward(
    fold_probs: list[np.ndarray],
    fold_targets: list[np.ndarray],
    *,
    cal_fraction: float = 0.5,
) -> tuple[list[TemperatureCalibrator], list[np.ndarray]]:
    """Para cada fold: usa la primera mitad como calibration, aplica τ a la segunda.

    Retorna (calibradores_por_fold, probs_calibradas_por_fold_segunda_mitad).
    """
    calibs: list[TemperatureCalibrator] = []
    cal_probs: list[np.ndarray] = []
    for probs, y in zip(fold_probs, fold_targets, strict=True):
        n_cal = int(len(probs) * cal_fraction)
        if n_cal < 30:
            calibs.append(TemperatureCalibrator(1.0))
            cal_probs.append(probs)
            continue
        cal = fit_temperature(probs[:n_cal], y[:n_cal])
        calibs.append(cal)
        cal_probs.append(cal.transform(probs[n_cal:]))
    return calibs, cal_probs
