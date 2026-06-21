"""Monte Carlo del Mundial 2026 — fase de grupos.

Cada iteración:
  1. Para cada partido de grupos, samplea (home_goals, away_goals) de la matriz
     Dixon-Coles del modelo (lam, mu, rho) construida con el feature store
     point-in-time vigente al cutoff.
  2. Acumula puntos por equipo (3W/1E/0L), GF, GA, GD.
  3. Ranquea dentro de cada grupo: pts → GD → GF → desempate aleatorio.
  4. Marca top-2 de cada grupo como clasificados directos; los 12 terceros se
     ordenan por (pts, GD, GF) y los 8 mejores también pasan.

Agrega sobre N iteraciones: P(1er lugar), P(top-2), P(clasifica), pts esperados,
GF/GA esperados.

Sin KO: el bracket requiere mapping del 3rd place a slot del cruce, que
depende del FIFA bracket definitivo. Queda como TODO; estructura modular permite
añadirlo.

Usage:
    uv run python scripts/simulate_wc2026.py --sims 10000 --asof 2026-06-11
    uv run python scripts/simulate_wc2026.py --sims 5000 --max-goals 6 --seed 42
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from worldcup_ml.features.builder import build_features
from worldcup_ml.ingest.results import load_results
from worldcup_ml.models.dixon_coles import FitConfig, fit, score_matrix
from worldcup_ml.paths import predictions_dir, reference_dir


PLACEHOLDER_PATTERNS = ("Winner", "Runner-up", "3rd Group", "Loser")

# Regex de placeholders en la columna home/away para R32 (FIFA WC2026).
_RE_GROUP_WINNER = re.compile(r"^Winner Group ([A-L])$")
_RE_GROUP_RUNNER = re.compile(r"^Runner-up Group ([A-L])$")
_RE_BEST_THIRD = re.compile(r"^3rd Group (.+)$")
_RE_R32_WINNER = re.compile(r"^Winner R32 Match (\d+)$")
_RE_R16_WINNER = re.compile(r"^Winner R16 Match (\d+)$")
_RE_QF_WINNER = re.compile(r"^Winner QF Match (\d+)$")
_RE_SF_WINNER = re.compile(r"^Winner SF Match (\d+)$")
_RE_SF_LOSER = re.compile(r"^Loser SF Match (\d+)$")


def _load_all_fixtures() -> pd.DataFrame:
    path = reference_dir() / "wc2026" / "wc2026_fixtures_context.csv"
    fx = pd.read_csv(path)
    fx["match_date"] = pd.to_datetime(fx["match_date"])
    return fx.reset_index(drop=True)


def _load_group_fixtures() -> pd.DataFrame:
    path = reference_dir() / "wc2026" / "wc2026_fixtures_context.csv"
    fx = pd.read_csv(path)
    fx["match_date"] = pd.to_datetime(fx["match_date"])
    pattern = "|".join(PLACEHOLDER_PATTERNS)
    real = (
        ~fx["home_team"].str.contains(pattern, case=False, na=False)
        & ~fx["away_team"].str.contains(pattern, case=False, na=False)
    )
    return fx[real].reset_index(drop=True)


def _derive_groups(fixtures: pd.DataFrame) -> dict[str, list[str]]:
    """Detecta los grupos por co-ocurrencia: 4 equipos que se enfrentan entre sí."""
    opp: dict[str, set[str]] = defaultdict(set)
    for _, m in fixtures.iterrows():
        opp[m["home_team"]].add(m["away_team"])
        opp[m["away_team"]].add(m["home_team"])

    assigned: set[str] = set()
    groups: dict[str, list[str]] = {}
    letter_idx = 0
    for team in sorted(opp.keys()):
        if team in assigned:
            continue
        group_members = {team, *opp[team]}
        if len(group_members) != 4:
            continue
        # Verifica que sea un grupo cerrado: cada miembro tiene a los otros 3 como opp.
        if all(opp[m] == (group_members - {m}) for m in group_members):
            label = chr(ord("A") + letter_idx)
            letter_idx += 1
            groups[label] = sorted(group_members)
            assigned |= group_members

    expected = 12
    if len(groups) != expected:
        print(f"WARN: derived {len(groups)} groups, expected {expected}; "
              f"unassigned: {sorted(set(opp) - assigned)}")
    return groups


def _build_score_matrices(
    dc_params, fixtures: pd.DataFrame, *, max_goals: int = 8,
) -> dict[int, np.ndarray]:
    """Precomputa la matriz de marcadores por partido (cached por index)."""
    out: dict[int, np.ndarray] = {}
    home_list = fixtures["home_team"].tolist()
    away_list = fixtures["away_team"].tolist()
    # Asumimos campo neutral para WC2026 (USA/CAN/MEX no son los locales de cada
    # partido — sólo MEX/USA/CAN cuando juegan en su país, pero la columna
    # neutral_venue del fixture context no la tenemos cargada aquí).
    neutral = np.ones(len(fixtures), dtype=bool)
    lam, mu = dc_params.lambda_mu(home_list, away_list, neutral)
    rho = dc_params.rho
    for i in range(len(fixtures)):
        out[i] = score_matrix(float(lam[i]), float(mu[i]), rho, max_goals=max_goals)
    return out


def _sample_outcomes(rng: np.random.Generator, matrices: dict[int, np.ndarray]
                     ) -> dict[int, tuple[int, int]]:
    """Para cada partido, samplea (h, a) ~ joint."""
    out = {}
    for i, mat in matrices.items():
        flat = mat.flatten()
        flat = flat / flat.sum()
        idx = rng.choice(len(flat), p=flat)
        n = mat.shape[0]
        out[i] = (int(idx // n), int(idx % n))
    return out


def _compute_standings(
    fixtures: pd.DataFrame,
    outcomes: dict[int, tuple[int, int]],
    groups: dict[str, list[str]],
    rng: np.random.Generator,
) -> dict[str, list[tuple[str, int, int, int, int]]]:
    """Devuelve por grupo lista ordenada [(team, pts, gd, gf, ga)]."""
    stats: dict[str, dict[str, list[int]]] = {
        g: {t: [0, 0, 0] for t in teams} for g, teams in groups.items()
    }
    # team → group label
    team_group = {t: g for g, teams in groups.items() for t in teams}

    for i, (hg, ag) in outcomes.items():
        m = fixtures.iloc[i]
        h, a = m["home_team"], m["away_team"]
        g_label = team_group.get(h)
        if g_label is None or h not in stats[g_label] or a not in stats[g_label]:
            continue
        sh, sa = stats[g_label][h], stats[g_label][a]
        sh[1] += hg; sh[2] += ag  # gf, ga
        sa[1] += ag; sa[2] += hg
        if hg > ag:
            sh[0] += 3
        elif hg < ag:
            sa[0] += 3
        else:
            sh[0] += 1
            sa[0] += 1

    out: dict[str, list[tuple[str, int, int, int, int]]] = {}
    for g_label, teams in groups.items():
        rows = []
        for t in teams:
            pts, gf, ga = stats[g_label][t]
            rows.append((t, pts, gf - ga, gf, ga))
        # Ordena por (pts, gd, gf) descending; tiebreak final por random
        rows.sort(key=lambda r: (r[1], r[2], r[3], rng.random()), reverse=True)
        out[g_label] = rows
    return out


def _best_thirds_ordered(standings: dict[str, list[tuple[str, int, int, int, int]]],
                          k: int = 8) -> list[tuple[str, str]]:
    """Devuelve los k terceros mejores ranqueados como [(team, group_label), ...]."""
    thirds = []
    for g_label, rows in standings.items():
        if len(rows) >= 3:
            t, pts, gd, gf, _ga = rows[2]
            thirds.append((t, g_label, pts, gd, gf))
    thirds.sort(key=lambda r: (r[2], r[3], r[4]), reverse=True)
    return [(t, g) for t, g, _, _, _ in thirds[:k]]


def _best_thirds(standings: dict[str, list[tuple[str, int, int, int, int]]],
                 k: int = 8) -> set[str]:
    """Ordena terceros lugares por (pts, gd, gf) y devuelve los top-k."""
    thirds = []
    for g_label, rows in standings.items():
        if len(rows) >= 3:
            t, pts, gd, gf, _ga = rows[2]
            thirds.append((t, pts, gd, gf))
    thirds.sort(key=lambda r: (r[1], r[2], r[3]), reverse=True)
    return {t for t, _, _, _ in thirds[:k]}


def _resolve_slot(
    label: str,
    standings: dict[str, list[tuple[str, int, int, int, int]]],
    best3_ordered: list[tuple[str, str]],
    ko_winners: dict[str, str],
) -> str | None:
    """Resuelve un placeholder de R32 (o rondas posteriores) a un team name concreto.

    Estrategia para 3rd places: el placeholder dice "3rd Group A/B/C/D/F" — entre
    los grupos listados, toma el 3er lugar que esté en best3_ordered. Si hay
    múltiples candidatos (los 8 best-3rds suelen incluir varios de la lista),
    elige el primero por ranking de best-third. Si ninguno califica, devuelve None
    (slot vacante, el otro equipo del cruce avanza).
    """
    m = _RE_GROUP_WINNER.match(label)
    if m:
        g = m.group(1)
        if g in standings and len(standings[g]) >= 1:
            return standings[g][0][0]
        return None
    m = _RE_GROUP_RUNNER.match(label)
    if m:
        g = m.group(1)
        if g in standings and len(standings[g]) >= 2:
            return standings[g][1][0]
        return None
    m = _RE_BEST_THIRD.match(label)
    if m:
        allowed = set(m.group(1).split("/"))
        for team, g in best3_ordered:
            if g in allowed:
                return team
        return None
    for pat, prefix in [(_RE_R32_WINNER, "R32_"), (_RE_R16_WINNER, "R16_"),
                        (_RE_QF_WINNER, "QF_"), (_RE_SF_WINNER, "SF_"),
                        (_RE_SF_LOSER, "SF_LOSER_")]:
        m2 = pat.match(label)
        if m2:
            key = f"{prefix}{m2.group(1)}"
            return ko_winners.get(key)
    # Equipo concreto (no placeholder)
    return label


def _sample_match_winner(rng: np.random.Generator, mat: np.ndarray
                         ) -> tuple[int, int, str]:
    """Samplea (h, a). Si empate, decide en penales con 50/50 (sin extra-time goals)."""
    flat = mat.flatten()
    flat = flat / flat.sum()
    idx = rng.choice(len(flat), p=flat)
    n = mat.shape[0]
    h, a = int(idx // n), int(idx % n)
    if h > a:
        return h, a, "home"
    if a > h:
        return h, a, "away"
    return h, a, "home" if rng.random() < 0.5 else "away"


def _simulate_ko(
    ko_fixtures: pd.DataFrame,
    dc_params,
    standings: dict[str, list[tuple[str, int, int, int, int]]],
    best3_ordered: list[tuple[str, str]],
    rng: np.random.Generator,
    max_goals: int = 8,
) -> tuple[str | None, dict[str, str]]:
    """Simula el bracket entero. Devuelve (champion, ko_winners_dict)."""
    ko = ko_fixtures.sort_values("match_date").reset_index(drop=True)
    rho = dc_params.rho
    ko_winners: dict[str, str] = {}
    match_keys = []
    for date_val in ko["match_date"]:
        d = date_val.date() if hasattr(date_val, "date") else date_val
        match_keys.append(d)

    # Asigna match_number secuencial por orden cronológico empezando en 73
    # (consistente con los Winner R32 Match 73-88 del CSV).
    for i, row in ko.iterrows():
        h_label, a_label = row["home_team"], row["away_team"]
        h = _resolve_slot(h_label, standings, best3_ordered, ko_winners)
        a = _resolve_slot(a_label, standings, best3_ordered, ko_winners)
        if h is None and a is None:
            continue
        if h is None:
            winner = a
        elif a is None:
            winner = h
        else:
            lam, mu = dc_params.lambda_mu([h], [a], [True])
            mat = score_matrix(float(lam[0]), float(mu[0]), rho, max_goals=max_goals)
            _hg, _ag, side = _sample_match_winner(rng, mat)
            winner = h if side == "home" else a

        # Tag para que rondas posteriores resuelvan via _RE_*_WINNER.
        match_num = 73 + i  # convención del CSV
        if i < 16:
            ko_winners[f"R32_{match_num}"] = winner
        elif i < 24:
            ko_winners[f"R16_{match_num}"] = winner
        elif i < 28:
            ko_winners[f"QF_{match_num}"] = winner
        elif i < 30:
            ko_winners[f"SF_{match_num}"] = winner
            loser = h if winner == a else a
            ko_winners[f"SF_LOSER_{match_num}"] = loser
        else:
            ko_winners[f"FINAL"] = winner

    return ko_winners.get("FINAL"), ko_winners


def simulate(n_sims: int, asof: pd.Timestamp, *, max_goals: int = 8,
             seed: int = 42, with_ko: bool = True) -> pd.DataFrame:
    print(f"loading data, training DC asof={asof.date()}...")
    feats = build_features(load_results())
    feats["match_date"] = pd.to_datetime(feats["match_date"])
    train = feats[feats["match_date"] < asof].dropna(
        subset=["home_goals", "away_goals"])
    dc = fit(train, asof=asof, config=FitConfig(verbose=False))

    fixtures = _load_group_fixtures()
    groups = _derive_groups(fixtures)
    matrices = _build_score_matrices(dc, fixtures, max_goals=max_goals)
    print(f"groups: {len(groups)}, group matches: {len(fixtures)}, "
          f"teams: {sum(len(t) for t in groups.values())}")

    ko_fixtures = None
    if with_ko:
        all_fx = _load_all_fixtures()
        pattern = "|".join(PLACEHOLDER_PATTERNS)
        ko_fixtures = all_fx[
            all_fx["home_team"].str.contains(pattern, case=False, na=False)
            | all_fx["away_team"].str.contains(pattern, case=False, na=False)
        ].copy()
        print(f"KO matches: {len(ko_fixtures)}")

    rng = np.random.default_rng(seed)
    # Acumuladores
    counts = defaultdict(lambda: {"1st": 0, "2nd": 0, "3rd": 0, "4th": 0,
                                   "advance": 0, "pts": 0, "gf": 0, "ga": 0,
                                   "gd": 0, "ko_r16": 0, "ko_qf": 0,
                                   "ko_sf": 0, "ko_final": 0, "champion": 0})
    for s in range(n_sims):
        outcomes = _sample_outcomes(rng, matrices)
        standings = _compute_standings(fixtures, outcomes, groups, rng)
        best3 = _best_thirds(standings)
        for _g, rows in standings.items():
            for pos, (t, pts, gd, gf, ga) in enumerate(rows):
                c = counts[t]
                c[["1st", "2nd", "3rd", "4th"][pos]] += 1
                if pos <= 1 or t in best3:
                    c["advance"] += 1
                c["pts"] += pts
                c["gf"] += gf
                c["ga"] += ga
                c["gd"] += gd

        if with_ko and ko_fixtures is not None and len(ko_fixtures) > 0:
            best3_ord = _best_thirds_ordered(standings, k=8)
            champion, ko_w = _simulate_ko(ko_fixtures, dc, standings, best3_ord,
                                            rng, max_goals=max_goals)
            # Conteos por ronda. Convención: R32 nums 73-88, R16 89-96, QF 97-100, SF 101-102, Final = 103.
            for k, v in ko_w.items():
                if k.startswith("R32_"):
                    counts[v]["ko_r16"] += 1
                elif k.startswith("R16_"):
                    counts[v]["ko_qf"] += 1
                elif k.startswith("QF_"):
                    counts[v]["ko_sf"] += 1
                elif k.startswith("SF_") and not k.startswith("SF_LOSER_"):
                    counts[v]["ko_final"] += 1
            if champion:
                counts[champion]["champion"] += 1

        if (s + 1) % max(1, n_sims // 10) == 0:
            print(f"  sim {s+1}/{n_sims}")

    rows = []
    team_group = {t: g for g, teams in groups.items() for t in teams}
    for t, c in counts.items():
        rows.append({
            "group": team_group.get(t, "?"),
            "team": t,
            "P_1st": c["1st"] / n_sims,
            "P_top2": (c["1st"] + c["2nd"]) / n_sims,
            "P_advance": c["advance"] / n_sims,
            "E[pts]": c["pts"] / n_sims,
            "E[gf]": c["gf"] / n_sims,
            "E[ga]": c["ga"] / n_sims,
            "E[gd]": c["gd"] / n_sims,
            "P_R16": c["ko_r16"] / n_sims,
            "P_QF": c["ko_qf"] / n_sims,
            "P_SF": c["ko_sf"] / n_sims,
            "P_Final": c["ko_final"] / n_sims,
            "P_Champion": c["champion"] / n_sims,
        })
    df = pd.DataFrame(rows).sort_values(["group", "P_advance"],
                                          ascending=[True, False]).reset_index(drop=True)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--asof", type=str, default="2026-06-11",
                    help="cutoff de entrenamiento (default: día del primer partido)")
    ap.add_argument("--max-goals", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=None,
                    help="parquet de salida; default predictions_dir/wc2026_full_sim.parquet")
    ap.add_argument("--no-ko", action="store_true",
                    help="solo fase de grupos; omite simulación del bracket KO")
    args = ap.parse_args()

    df = simulate(args.sims, pd.Timestamp(args.asof),
                  max_goals=args.max_goals, seed=args.seed,
                  with_ko=not args.no_ko)
    out_path = Path(args.out) if args.out else (
        predictions_dir() / "wc2026_full_sim.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"\nsaved → {out_path}\n")

    # Top-15 candidatos al título.
    if not args.no_ko:
        print("=== Top-15 candidatos al título ===")
        print(df.sort_values("P_Champion", ascending=False).head(15)[
            ["team", "group", "P_advance", "P_R16", "P_QF", "P_SF",
             "P_Final", "P_Champion"]].to_string(
            index=False, float_format="{:.3f}".format))
        print()

    # Resumen por grupo.
    for g, sub in df.groupby("group"):
        print(f"\n=== Group {g} ===")
        print(sub[["team", "P_advance", "P_top2", "P_1st", "E[pts]",
                   "E[gf]", "E[ga]"]].to_string(index=False,
                                                  float_format="{:.3f}".format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
