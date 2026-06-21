"""Tests para `eval/calibration.py` (temperature scaling W/D/L)."""

from __future__ import annotations

import numpy as np
import pytest

from worldcup_ml.eval.calibration import (
    TemperatureCalibrator,
    fit_temperature,
)


def test_identity_temperature_returns_input() -> None:
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    out = TemperatureCalibrator(1.0).transform(probs)
    np.testing.assert_allclose(out, probs, atol=1e-9)


def test_transform_preserves_row_sums() -> None:
    rng = np.random.default_rng(42)
    raw = rng.dirichlet([1.0, 1.0, 1.0], size=50)
    out = TemperatureCalibrator(2.5).transform(raw)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-9)


def test_high_temperature_smooths_probs() -> None:
    """τ grande → probabilidades cercanas a (1/3, 1/3, 1/3)."""
    probs = np.array([[0.9, 0.05, 0.05]])
    smoothed = TemperatureCalibrator(50.0).transform(probs)
    assert max(smoothed[0]) < 0.5
    assert min(smoothed[0]) > 0.2


def test_low_temperature_sharpens_probs() -> None:
    """τ pequeño → probabilidades más extremas (cercanas a one-hot)."""
    probs = np.array([[0.5, 0.3, 0.2]])
    sharp = TemperatureCalibrator(0.2).transform(probs)
    assert sharp[0, 0] > 0.9


def test_fit_temperature_finds_optimal_for_overconfident() -> None:
    """Modelo sobre-confiado (genera one-hot pero realidad uniforme) → τ > 1."""
    n = 500
    rng = np.random.default_rng(0)
    # Modelo predice siempre clase 0 con prob 0.9; realidad: 1/3 cada clase.
    probs = np.tile([0.9, 0.05, 0.05], (n, 1))
    y_true = rng.integers(0, 3, size=n)
    cal = fit_temperature(probs, y_true)
    assert cal.temperature > 1.0


def test_fit_temperature_returns_calibrator() -> None:
    rng = np.random.default_rng(1)
    probs = rng.dirichlet([2.0, 2.0, 2.0], size=200)
    y_true = rng.integers(0, 3, size=200)
    cal = fit_temperature(probs, y_true)
    assert isinstance(cal, TemperatureCalibrator)
    assert 0.1 <= cal.temperature <= 10.0
