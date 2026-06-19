"""CLI: `python -m worldcup_ml.models.cli train [--model dc|ml] [...]`."""

from __future__ import annotations

import argparse
import pickle

import pandas as pd

from ..features.builder import build_features
from ..ingest.results import load_results
from ..paths import features_dir
from .dixon_coles import FitConfig, fit
from .ml_lambda import fit_lambda_model


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Entrena y persiste modelos.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="entrenar modelo")
    t.add_argument("--model", choices=["dc", "ml"], default="dc")
    t.add_argument("--half-life", type=float, default=365.0)
    t.add_argument("--min-team-matches", type=int, default=20)
    t.add_argument("--lookback-years", type=int, default=10)
    t.add_argument("--out", default=None)
    args = p.parse_args(argv)

    f = build_features(load_results())
    if args.model == "dc":
        cfg = FitConfig(
            half_life_days=args.half_life,
            min_team_matches=args.min_team_matches,
            train_lookback_years=args.lookback_years,
            verbose=True,
        )
        params = fit(f.dropna(subset=["home_goals", "away_goals"]), config=cfg)
        out = args.out or (features_dir().parent / "models" / "dc.pkl")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as fh:
            pickle.dump(params, fh)
        print(f"saved DC model to {out} (teams={len(params.teams)}, "
              f"gamma={params.gamma:.4f}, rho={params.rho:.4f})")
    else:
        model = fit_lambda_model(f.dropna(subset=["home_goals", "away_goals"]),
                                 val_fraction=0.1, num_boost_round=2000)
        out = args.out or (features_dir().parent / "models" / "ml_lambda.pkl")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as fh:
            pickle.dump(model, fh)
        print(f"saved ML λ model to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
