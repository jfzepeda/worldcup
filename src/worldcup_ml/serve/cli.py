"""CLI: `python -m worldcup_ml.serve.cli [--fixtures path.csv] [--out path.parquet]`."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from tabulate import tabulate

from ..ingest.fixtures import load_pending_fixtures
from ..models.dixon_coles import score_matrix
from ..paths import predictions_dir
from .predict import predict_fixtures, predictions_to_dataframe


def _print_scoreline_grid(home: str, away: str, lam: float, mu: float, rho: float,
                          max_grid: int = 6, top_k: int = 15) -> None:
    mat = score_matrix(lam, mu, rho, max_goals=10)
    print(f"\n=== {home} vs {away}   λ={lam:.3f}  μ={mu:.3f} ===")
    header = "       " + "  ".join(f"a={j:<2d}" for j in range(max_grid + 1))
    print(header)
    for i in range(max_grid + 1):
        row = "  ".join(f"{mat[i, j]*100:5.2f}%" for j in range(max_grid + 1))
        print(f"  h={i}  {row}")
    flat = mat.flatten()
    idx = np.argsort(flat)[::-1][:top_k]
    n = mat.shape[0]
    print(f"  top-{top_k}:")
    for k, i in enumerate(idx, 1):
        h, a = int(i // n), int(i % n)
        print(f"    {k:2d}. {h}-{a:<2d} {flat[i]*100:5.2f}%")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Predicción de fixtures pendientes.")
    p.add_argument("--fixtures", default=None,
                   help="CSV con fixtures; por defecto data/raw/fixtures_pending.csv")
    p.add_argument("--date", default=None,
                   help="filtra fixtures por fecha exacta (YYYY-MM-DD)")
    p.add_argument("--out", default=None, help="parquet de salida")
    p.add_argument("--full-grid", action="store_true",
                   help="imprime la matriz completa de marcadores y top-15 por fixture")
    p.add_argument("--wc2026-adjust", action="store_true",
                   help="aplica capa post-hoc para fixtures WC2026 cuyo (home,away,date) "
                        "esté en wc2026_fixtures_context.csv")
    p.add_argument("--no-calibrate", action="store_true",
                   help="omite temperature scaling persistido en data/models/calibration.json")
    args = p.parse_args(argv)

    if args.fixtures:
        fx = pd.read_csv(args.fixtures, parse_dates=["match_date"])
        fx["match_date"] = pd.to_datetime(fx["match_date"]).dt.date
    else:
        fx = load_pending_fixtures()

    if args.date:
        target = pd.to_datetime(args.date).date()
        fx = fx[fx["match_date"] == target]

    if fx.empty:
        print("no fixtures to predict")
        return 0

    preds = predict_fixtures(fx, wc2026_adjust=args.wc2026_adjust,
                              calibrate=not args.no_calibrate)
    df = predictions_to_dataframe(preds)
    out_path = args.out or (predictions_dir() / "predictions.parquet")
    df.to_parquet(out_path, index=False)
    cols = ["match_date", "stage", "home_team", "away_team",
            "p_home_win", "p_draw", "p_away_win",
            "expected_goals_total", "over_2_5", "btts",
            "top1_scoreline", "top1_prob"]
    print(tabulate(df[cols], headers="keys", tablefmt="github", floatfmt=".3f", showindex=False))

    if args.full_grid:
        # Necesitamos rho del fit interno; predict_fixtures lo entrenó pero no lo expone.
        # Re-derivamos λ/μ desde el DataFrame ya producido y entrenamos un DC ligero
        # para obtener rho (alternativa: persistir rho como parte del output).
        # Para mantenerlo simple usamos el rho por defecto típico de eloratings DC.
        import pickle as _pickle  # noqa: PLC0415

        from ..paths import features_dir as _features_dir  # noqa: PLC0415
        try:
            with open(_features_dir().parent / "models" / "dc.pkl", "rb") as fh:
                params = _pickle.load(fh)
            rho = params.rho
        except FileNotFoundError:
            rho = -0.09
            print(f"\n[warn] dc.pkl no encontrado; usando rho={rho}")
        for p_ in preds:
            _print_scoreline_grid(p_.home_team, p_.away_team,
                                  p_.lam_home, p_.mu_away, rho)
    print(f"\nwrote {len(df)} predictions to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
