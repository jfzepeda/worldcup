"""Tests para scripts/simulate_wc2026.py — funciones puras."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Inyecta scripts/ en el path para importar el módulo.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from simulate_wc2026 import (  # noqa: E402
    _best_thirds,
    _compute_standings,
    _derive_groups,
)


def test_derive_groups_simple_4team_group() -> None:
    fixtures = pd.DataFrame([
        {"home_team": "A", "away_team": "B"},
        {"home_team": "A", "away_team": "C"},
        {"home_team": "A", "away_team": "D"},
        {"home_team": "B", "away_team": "C"},
        {"home_team": "B", "away_team": "D"},
        {"home_team": "C", "away_team": "D"},
    ])
    groups = _derive_groups(fixtures)
    assert len(groups) == 1
    assert set(next(iter(groups.values()))) == {"A", "B", "C", "D"}


def test_derive_groups_two_groups() -> None:
    fixtures = []
    for g in [["A", "B", "C", "D"], ["E", "F", "G", "H"]]:
        for i in range(4):
            for j in range(i + 1, 4):
                fixtures.append({"home_team": g[i], "away_team": g[j]})
    groups = _derive_groups(pd.DataFrame(fixtures))
    assert len(groups) == 2


def test_compute_standings_simple() -> None:
    """A vence a B 2-0; A y C empatan 1-1; B vence a C 1-0; etc."""
    fixtures = pd.DataFrame([
        {"home_team": "A", "away_team": "B"},
        {"home_team": "A", "away_team": "C"},
        {"home_team": "A", "away_team": "D"},
        {"home_team": "B", "away_team": "C"},
        {"home_team": "B", "away_team": "D"},
        {"home_team": "C", "away_team": "D"},
    ])
    outcomes = {
        0: (2, 0),  # A beats B
        1: (1, 1),  # A draws C
        2: (3, 0),  # A beats D
        3: (1, 0),  # B beats C
        4: (2, 1),  # B beats D
        5: (1, 1),  # C draws D
    }
    groups = {"A": ["A", "B", "C", "D"]}
    rng = np.random.default_rng(0)
    standings = _compute_standings(fixtures, outcomes, groups, rng)
    rows = standings["A"]
    # A: 1W (A-B), 1D (A-C), 1W (A-D) = 7 pts
    # B: 1L, 1W, 1W = 6 pts
    # C: 1D, 1L, 1D = 2 pts
    # D: 1L, 1L, 1D = 1 pt
    pts_by_team = {t: p for t, p, _gd, _gf, _ga in rows}
    assert pts_by_team["A"] == 7
    assert pts_by_team["B"] == 6
    assert pts_by_team["C"] == 2
    assert pts_by_team["D"] == 1


def test_best_thirds_picks_top_k() -> None:
    standings = {
        "A": [("a1", 9, 5, 8, 3), ("a2", 6, 2, 5, 3), ("a3", 4, 0, 3, 3), ("a4", 0, -7, 1, 8)],
        "B": [("b1", 7, 3, 6, 3), ("b2", 5, 1, 4, 3), ("b3", 3, -1, 2, 3), ("b4", 1, -3, 1, 4)],
    }
    top1 = _best_thirds(standings, k=1)
    assert top1 == {"a3"}    # 4 pts beats 3 pts


@pytest.mark.parametrize("k,expected_size", [(0, 0), (1, 1), (2, 2)])
def test_best_thirds_size(k: int, expected_size: int) -> None:
    standings = {
        "A": [("a1", 9, 5, 8, 3), ("a2", 6, 2, 5, 3), ("a3", 4, 0, 3, 3), ("a4", 0, -7, 1, 8)],
        "B": [("b1", 7, 3, 6, 3), ("b2", 5, 1, 4, 3), ("b3", 3, -1, 2, 3), ("b4", 1, -3, 1, 4)],
    }
    assert len(_best_thirds(standings, k=k)) == expected_size
