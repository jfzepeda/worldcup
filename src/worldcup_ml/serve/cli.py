"""CLI: `python -m worldcup_ml.serve.cli [--fixtures path.csv] [--out path.parquet]`."""

from __future__ import annotations

import argparse

import pandas as pd
from tabulate import tabulate

from ..ingest.fixtures import load_pending_fixtures
from ..paths import predictions_dir
from .predict import predict_fixtures, predictions_to_dataframe


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Predicción de fixtures pendientes.")
    p.add_argument("--fixtures", default=None,
                   help="CSV con fixtures; por defecto data/raw/fixtures_pending.csv")
    p.add_argument("--date", default=None,
                   help="filtra fixtures por fecha exacta (YYYY-MM-DD)")
    p.add_argument("--out", default=None, help="parquet de salida")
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

    preds = predict_fixtures(fx)
    df = predictions_to_dataframe(preds)
    out_path = args.out or (predictions_dir() / "predictions.parquet")
    df.to_parquet(out_path, index=False)
    cols = ["match_date", "stage", "home_team", "away_team",
            "p_home_win", "p_draw", "p_away_win",
            "expected_goals_total", "over_2_5", "btts",
            "top1_scoreline", "top1_prob"]
    print(tabulate(df[cols], headers="keys", tablefmt="github", floatfmt=".3f", showindex=False))
    print(f"\nwrote {len(df)} predictions to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
