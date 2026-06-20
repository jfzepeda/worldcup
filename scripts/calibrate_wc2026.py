"""Calibra altitude_per_1000m y rest_days de AdjustCoefs sobre Mundiales pasados.

Método
------
1) Cargamos `calibration_inputs.json` (256 partidos WC 2010-2022 + diccionario
   city -> altitud_m).
2) Para cada partido añadimos:
   - altitude_m del venue (faltantes -> drop con log).
   - elo_diff_pre = elo_home_pre - elo_away_pre (snapshot point-in-time) usando
     el mismo módulo `worldcup_ml.features.elo`.
   - rest_days_{home,away}: días desde el último partido del equipo
     (cualquier competición), calculado del dataset raw filtrando match_date <
     this_match_date. Falta -> NaN -> excluido del fit de rest.
3) Modelo altitude:
       away_goals ~ Poisson(exp(b0 + b1 * elo_diff_centered + b2 * altitude_z))
       altitude_z = (altitude_m - 1000) / 1000  (match al definidor en código)
       elo_diff_centered = (elo_away - elo_home) / 100  (mide ventaja del visitante)
   El coeficiente b2 es el estimado de `altitude_per_1000m` para λ_away.
   (Comparable directo con prior -0.03.)

4) Modelo rest_days:
   En el modelo de producción, rest entra como
       log λ_home += coef * (rest_h - rest_a)
       log λ_away -= coef * (rest_h - rest_a)
   Estimamos coef joint stackeando ambos lados con una indicadora `is_home`
   (+1 home, -1 away) y la covariable `rest_diff = rest_h - rest_a` así:
       log E[goals] = b0 + b_side * is_home + b_elo * elo_advantage_for_side
                       + coef * is_home * rest_diff
   Esto identifica `coef` con signo y la magnitud directa.

5) Como un Mundial es 100 % en cancha neutral, neutral_venue=True para todos,
   no hay efecto de ventaja de campo "puro" contaminando los signos.

Salida: imprime los coeficientes + p-values y escribe `summary` final.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

# Resolve repo root and import the project module for point-in-time ELO.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from worldcup_ml.features.elo import compute_elo_snapshots  # noqa: E402

DATA_DIR = Path(os.environ.get(
    "WCML_DATA_DIR",
    "/Users/juanfelipezepeda/Developer/ml-lab/worldcup/data",
))
INPUTS = DATA_DIR / "calibration_inputs.json"
RAW_RESULTS = DATA_DIR / "raw" / "results.parquet"


def load_inputs() -> tuple[pd.DataFrame, dict[str, float]]:
    payload = json.loads(INPUTS.read_text())
    wc = pd.DataFrame(payload["wc_matches"])
    wc["match_date"] = pd.to_datetime(wc["match_date"])
    alt = payload["city_altitudes"]
    return wc, alt


def attach_altitude(wc: pd.DataFrame, city_alt: dict[str, float]) -> pd.DataFrame:
    wc = wc.copy()
    wc["altitude_m"] = wc["city"].map(city_alt).astype(float)
    missing = wc["altitude_m"].isna().sum()
    if missing:
        cities = sorted(set(wc.loc[wc["altitude_m"].isna(), "city"]))
        print(f"[warn] {missing} matches dropped: missing altitude for {cities}")
    return wc.dropna(subset=["altitude_m"]).reset_index(drop=True)


def attach_elo(wc: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time ELO: snapshots tomados del dataset RAW completo.

    Reutilizamos `compute_elo_snapshots` sobre todo el dataset histórico para
    que el snapshot de cada WC match sea exactamente el rating PRE-kickoff.
    """
    raw = pd.read_parquet(RAW_RESULTS)
    raw["match_date"] = pd.to_datetime(raw["match_date"])
    needed = ["match_id", "match_date", "home_team", "away_team",
              "home_goals", "away_goals", "competition", "neutral_venue"]
    snaps = compute_elo_snapshots(raw[needed])
    out = wc.merge(snaps, on="match_id", how="left")
    miss = out["elo_home_pre"].isna().sum()
    if miss:
        print(f"[warn] {miss} matches missing elo snapshot; dropping")
    out = out.dropna(subset=["elo_home_pre", "elo_away_pre"]).reset_index(drop=True)
    out["elo_diff_home_minus_away"] = (out["elo_home_pre"] - out["elo_away_pre"]) / 100.0
    return out


def attach_rest_days(wc: pd.DataFrame) -> pd.DataFrame:
    """rest_days_{home,away}: días desde el último partido (cualquier competición).

    Búsqueda en RAW por equipo, tomando max(match_date) con match_date < target.
    """
    raw = pd.read_parquet(RAW_RESULTS)
    raw["match_date"] = pd.to_datetime(raw["match_date"])

    # Long format: una fila por (team, match_date) para cada partido jugado con marcador.
    raw_played = raw.dropna(subset=["home_goals", "away_goals"])
    long_h = raw_played[["home_team", "match_date"]].rename(columns={"home_team": "team"})
    long_a = raw_played[["away_team", "match_date"]].rename(columns={"away_team": "team"})
    long = pd.concat([long_h, long_a], ignore_index=True)
    long = long.sort_values(["team", "match_date"]).reset_index(drop=True)

    # Para cada (team, target_date), busca último partido anterior estricto.
    def last_before(team: str, date: pd.Timestamp) -> pd.Timestamp | None:
        sub = long[long["team"] == team]
        prev = sub.loc[sub["match_date"] < date, "match_date"]
        return prev.max() if not prev.empty else None

    rest_h, rest_a = [], []
    for row in wc.itertuples(index=False):
        d = pd.to_datetime(row.match_date)
        last_h = last_before(row.home_team, d)
        last_a = last_before(row.away_team, d)
        rest_h.append((d - last_h).days if pd.notna(last_h) else np.nan)
        rest_a.append((d - last_a).days if pd.notna(last_a) else np.nan)

    wc = wc.copy()
    wc["rest_days_home"] = rest_h
    wc["rest_days_away"] = rest_a
    wc["rest_days_diff"] = wc["rest_days_home"] - wc["rest_days_away"]
    return wc


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------

def fit_altitude(df: pd.DataFrame) -> dict:
    """Poisson GLM sobre away_goals con altitude_z y ELO.

    altitude_z = (altitude_m - 1000) / 1000  (mismo centrado que producción).
    elo_advantage_away = (elo_away - elo_home) / 100.
    Modelo:
        log E[away_goals] = b0 + b_elo * elo_adv_away + b_alt * altitude_z
    El estimado de `altitude_per_1000m` es b_alt.
    """
    dat = df.dropna(subset=["altitude_m", "elo_home_pre", "elo_away_pre",
                            "away_goals"]).copy()
    dat["altitude_z"] = (dat["altitude_m"] - 1000.0) / 1000.0
    dat["elo_adv_away"] = (dat["elo_away_pre"] - dat["elo_home_pre"]) / 100.0

    X = sm.add_constant(dat[["elo_adv_away", "altitude_z"]])
    y = dat["away_goals"].astype(float)
    model = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    return {
        "n": int(len(dat)),
        "coef": float(model.params["altitude_z"]),
        "stderr": float(model.bse["altitude_z"]),
        "pvalue": float(model.pvalues["altitude_z"]),
        "elo_coef": float(model.params["elo_adv_away"]),
        "elo_pvalue": float(model.pvalues["elo_adv_away"]),
        "aic": float(model.aic),
        "summary": str(model.summary()),
    }


def fit_rest(df: pd.DataFrame) -> dict:
    """Joint Poisson GLM sobre ambos lados.

    Stack (home, away) -> 2N obs. Variables:
        side   = +1 home, -1 away  (constante asimétrica de ventaja de campo,
                  aunque para WC todo es neutral, lo dejamos por seguridad)
        elo_adv_side = (elo_self - elo_opp) / 100   (asimétrico)
        rest_diff_signed = side * (rest_h - rest_a)
            -> en home queda +(rest_h - rest_a), en away queda -(rest_h - rest_a),
               idéntico a cómo entra en producción.

    log E[goals_side] = b0 + b_side * side + b_elo * elo_adv_side
                        + coef * rest_diff_signed
    El estimado de `rest_days` es `coef`.
    """
    dat = df.dropna(subset=["rest_days_home", "rest_days_away",
                            "elo_home_pre", "elo_away_pre"]).copy()
    if len(dat) == 0:
        return {"n": 0, "coef": None}

    rest_diff = dat["rest_days_home"] - dat["rest_days_away"]
    elo_h = dat["elo_home_pre"]
    elo_a = dat["elo_away_pre"]

    home = pd.DataFrame({
        "y": dat["home_goals"].astype(float).values,
        "side": +1.0,
        "elo_adv_side": ((elo_h - elo_a) / 100.0).values,
        "rest_diff_signed": (+1.0 * rest_diff).values,
    })
    away = pd.DataFrame({
        "y": dat["away_goals"].astype(float).values,
        "side": -1.0,
        "elo_adv_side": ((elo_a - elo_h) / 100.0).values,
        "rest_diff_signed": (-1.0 * rest_diff).values,
    })
    stacked = pd.concat([home, away], ignore_index=True)

    X = sm.add_constant(stacked[["side", "elo_adv_side", "rest_diff_signed"]])
    y = stacked["y"]
    model = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    return {
        "n": int(len(dat)),
        "n_stacked": int(len(stacked)),
        "coef": float(model.params["rest_diff_signed"]),
        "stderr": float(model.bse["rest_diff_signed"]),
        "pvalue": float(model.pvalues["rest_diff_signed"]),
        "elo_coef": float(model.params["elo_adv_side"]),
        "elo_pvalue": float(model.pvalues["elo_adv_side"]),
        "side_coef": float(model.params["side"]),
        "side_pvalue": float(model.pvalues["side"]),
        "aic": float(model.aic),
        "summary": str(model.summary()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> dict:
    print(f"[i] Loading inputs from {INPUTS}")
    wc, city_alt = load_inputs()
    print(f"[i] Loaded {len(wc)} WC matches, {len(city_alt)} city altitudes")

    wc = attach_altitude(wc, city_alt)
    print(f"[i] After altitude join: n={len(wc)}")

    wc = attach_elo(wc)
    print(f"[i] After ELO join: n={len(wc)}")

    wc = attach_rest_days(wc)
    nrest = wc.dropna(subset=["rest_days_home", "rest_days_away"]).shape[0]
    print(f"[i] Rest_days available for {nrest}/{len(wc)} matches")

    print("\n[i] --- Altitude fit (Poisson GLM on away_goals) ---")
    alt_res = fit_altitude(wc)
    print(alt_res["summary"])
    print(f"  altitude_per_1000m = {alt_res['coef']:.4f}  "
          f"(SE={alt_res['stderr']:.4f}, p={alt_res['pvalue']:.4f})  prior=-0.03")

    print("\n[i] --- Rest_days fit (Joint Poisson GLM, both sides) ---")
    rest_res = fit_rest(wc)
    if rest_res.get("coef") is not None:
        print(rest_res["summary"])
        print(f"  rest_days = {rest_res['coef']:.4f}  "
              f"(SE={rest_res['stderr']:.4f}, p={rest_res['pvalue']:.4f})  prior=+0.03")
    else:
        print("  rest_days fit skipped (insufficient data)")

    out = {
        "altitude_per_1000m": alt_res["coef"],
        "rest_days": rest_res.get("coef"),
        "n_matches": int(len(wc)),
        "altitude_stats": {
            "stderr": alt_res["stderr"],
            "pvalue": alt_res["pvalue"],
            "elo_coef": alt_res["elo_coef"],
            "elo_pvalue": alt_res["elo_pvalue"],
            "aic": alt_res["aic"],
            "n": alt_res["n"],
        },
        "rest_stats": {
            "stderr": rest_res.get("stderr"),
            "pvalue": rest_res.get("pvalue"),
            "elo_coef": rest_res.get("elo_coef"),
            "elo_pvalue": rest_res.get("elo_pvalue"),
            "side_coef": rest_res.get("side_coef"),
            "side_pvalue": rest_res.get("side_pvalue"),
            "aic": rest_res.get("aic"),
            "n": rest_res.get("n"),
            "n_stacked": rest_res.get("n_stacked"),
        },
    }
    print("\n[i] Result:")
    print(json.dumps({k: v for k, v in out.items()
                      if k in ("altitude_per_1000m", "rest_days", "n_matches")},
                     indent=2))
    return out


if __name__ == "__main__":
    main()
