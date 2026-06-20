"""Unit tests para la capa de ajuste WC2026.

Cubre identidad, cap, signo de altitud, signo de gap de squad, y fallback
cuando un equipo no está en el snapshot.
"""

from __future__ import annotations

import pytest

from worldcup_ml.features.wc2026_context import FixtureContext
from worldcup_ml.serve.wc2026_adjust import (
    AdjustCoefs,
    adjust_lambdas,
)

# Coefs con solo squad activo (para aislar tests del componente físico).
SQUAD_ONLY = AdjustCoefs(
    squad_value=0.05, pct_top5=0.03, avg_caps=0.02,
    altitude_per_1000m=0.0, travel_per_1000km=0.0, rest_days=0.0,
)
# Coefs con solo altitud activa.
ALT_ONLY = AdjustCoefs(
    squad_value=0.0, pct_top5=0.0, avg_caps=0.0,
    altitude_per_1000m=-0.03,
    travel_per_1000km=0.0, rest_days=0.0,
)


def test_identity_same_team_vs_itself():
    """Equipo contra sí mismo + sin fixture_ctx → λ inalterado (delta_z=0)."""
    r = adjust_lambdas(
        lam_home=1.5, lam_away=1.2,
        home_team="Brazil", away_team="Brazil",
        fixture_ctx=None,
        coefs=SQUAD_ONLY,
    )
    assert r.lam_home == pytest.approx(1.5)
    assert r.lam_away == pytest.approx(1.2)
    assert r.log_delta_home == pytest.approx(0.0)
    assert r.log_delta_away == pytest.approx(0.0)
    assert r.applied is True   # componentes presentes pero todos cero


def test_cap_clips_extreme_input():
    """Si la suma cruda > cap, el ajuste se recorta al cap."""
    # Damos un cap chiquito y coefs grandes para forzar el recorte.
    coefs = AdjustCoefs(
        squad_value=1.0,   # 1.0 por z (irreal pero útil para el test)
        pct_top5=0.0, avg_caps=0.0,
        altitude_per_1000m=0.0, travel_per_1000km=0.0, rest_days=0.0,
        log_cap=0.10,
    )
    # Brasil tiene squad_value alto y Honduras bajo → gap z grande.
    r = adjust_lambdas(
        lam_home=1.0, lam_away=1.0,
        home_team="Brazil", away_team="Qatar",
        fixture_ctx=None,
        coefs=coefs,
    )
    assert r.log_delta_home == pytest.approx(0.10, abs=1e-9)
    assert r.log_delta_away == pytest.approx(-0.10, abs=1e-9)


def test_altitude_reduces_away_lambda():
    """A mayor altitud, λ_away disminuye y λ_home no cambia."""
    base = FixtureContext(
        altitude_m=0.0, travel_km_home=0.0, travel_km_away=0.0,
        rest_days_home=None, rest_days_away=None,
    )
    high = FixtureContext(
        altitude_m=2240.0, travel_km_home=0.0, travel_km_away=0.0,
        rest_days_home=None, rest_days_away=None,
    )
    # Equipos no en snapshot → squad diff = 0; solo altitud queda.
    r_base = adjust_lambdas(1.5, 1.2, "Unknown1", "Unknown2", base, ALT_ONLY)
    r_high = adjust_lambdas(1.5, 1.2, "Unknown1", "Unknown2", high, ALT_ONLY)

    assert r_base.lam_home == pytest.approx(1.5)
    assert r_high.lam_home == pytest.approx(1.5)
    assert r_high.lam_away < r_base.lam_away
    # Sanity: Azteca centrado a 1000m → contribución −0.03 * 1.24 ≈ −0.0372
    assert r_high.log_delta_away == pytest.approx(-0.0372, abs=1e-3)


def test_squad_gap_moves_lambdas_correct_direction():
    """Home con z alto vs away con z bajo → λ_home sube, λ_away baja."""
    r = adjust_lambdas(
        lam_home=1.5, lam_away=1.2,
        home_team="Brazil",     # squad_value alto
        away_team="Qatar",   # squad_value bajo
        fixture_ctx=None,
        coefs=SQUAD_ONLY,
    )
    assert r.lam_home > 1.5
    assert r.lam_away < 1.2
    assert r.log_delta_home > 0
    assert r.log_delta_away < 0


def test_missing_snapshot_falls_back_silently():
    """Si ambos equipos están fuera del snapshot y no hay ctx → no aplica."""
    r = adjust_lambdas(
        lam_home=1.5, lam_away=1.2,
        home_team="Atlantis", away_team="Wakanda",
        fixture_ctx=None,
        coefs=SQUAD_ONLY,
    )
    assert r.applied is False
    assert r.lam_home == pytest.approx(1.5)
    assert r.lam_away == pytest.approx(1.2)
    assert r.log_delta_home == pytest.approx(0.0)
    assert r.log_delta_away == pytest.approx(0.0)
