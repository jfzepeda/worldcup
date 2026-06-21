"""Tests para IsotonicCalibrator + fit_isotonic."""

from __future__ import annotations

import numpy as np
import pytest

from worldcup_ml.eval.calibration import (
    IsotonicCalibrator,
    fit_isotonic,
)


def test_empty_isotonic_returns_input() -> None:
    cal = IsotonicCalibrator(irs=[])
    probs = np.array([[0.5, 0.3, 0.2]])
    out = cal.transform(probs)
    np.testing.assert_allclose(out, probs)


def test_fit_isotonic_produces_3_classes() -> None:
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([2, 2, 2], size=300)
    y = rng.integers(0, 3, size=300)
    cal = fit_isotonic(probs, y)
    assert len(cal.irs) == 3


def test_isotonic_output_normalizes_to_one() -> None:
    rng = np.random.default_rng(1)
    probs = rng.dirichlet([2, 2, 2], size=300)
    y = rng.integers(0, 3, size=300)
    cal = fit_isotonic(probs, y)
    out = cal.transform(probs)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-9)


def test_isotonic_calibration_improves_overconfident() -> None:
    """Modelo sobre-confiado en clase 0; realidad uniforme → calibración debe suavizar."""
    n = 600
    rng = np.random.default_rng(2)
    probs = np.tile([0.9, 0.05, 0.05], (n, 1))
    y = rng.integers(0, 3, size=n)
    cal = fit_isotonic(probs, y)
    out = cal.transform(probs)
    # Después de calibrar, P(clase 0) debe acercarse a 1/3.
    assert out[:, 0].mean() == pytest.approx(1/3, abs=0.1)


def test_serialize_roundtrip() -> None:
    rng = np.random.default_rng(3)
    probs = rng.dirichlet([2, 2, 2], size=200)
    y = rng.integers(0, 3, size=200)
    cal = fit_isotonic(probs, y)
    d = cal.to_dict()
    cal2 = IsotonicCalibrator.from_dict(d)
    out1 = cal.transform(probs)
    out2 = cal2.transform(probs)
    np.testing.assert_allclose(out1, out2, atol=1e-6)
